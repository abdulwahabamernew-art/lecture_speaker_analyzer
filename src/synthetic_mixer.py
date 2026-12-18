"""Deterministic synthetic 2-speaker mixture generator for Phase 1 diarization."""

from __future__ import annotations

import json
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.rttm_utils import SpeakerSegment, merge_adjacent_segments, write_rttm

TARGET_SR = 16000


@dataclass(frozen=True)
class ScenarioConfig:
    """Parameters defining a controlled 2-speaker synthetic scenario."""

    name: str
    duration_sec: float
    majority_ratio: float
    overlap_ratio: float
    maj_turn_range: Tuple[float, float]
    min_turn_range: Tuple[float, float]
    gap_range: Tuple[float, float]
    snr_db: float
    rt60_sec: float
    mic_dist_a: float
    mic_dist_b: float


SCENARIO_PRESETS: Dict[str, ScenarioConfig] = {
    "S1_clean": ScenarioConfig(
        name="S1_clean",
        duration_sec=120.0,
        majority_ratio=0.50,
        overlap_ratio=0.00,
        maj_turn_range=(3.0, 8.0),
        min_turn_range=(3.0, 8.0),
        gap_range=(0.3, 0.8),
        snr_db=20.0,
        rt60_sec=0.30,
        mic_dist_a=1.0,
        mic_dist_b=1.0,
    ),
    "S2_overlap": ScenarioConfig(
        name="S2_overlap",
        duration_sec=120.0,
        majority_ratio=0.50,
        overlap_ratio=0.15,
        maj_turn_range=(3.0, 8.0),
        min_turn_range=(3.0, 8.0),
        gap_range=(0.2, 0.6),
        snr_db=20.0,
        rt60_sec=0.30,
        mic_dist_a=1.0,
        mic_dist_b=1.0,
    ),
    "S3_imbalanced": ScenarioConfig(
        name="S3_imbalanced",
        duration_sec=120.0,
        majority_ratio=0.85,
        overlap_ratio=0.05,
        maj_turn_range=(6.0, 14.0),
        min_turn_range=(1.0, 3.0),
        gap_range=(0.2, 0.6),
        snr_db=20.0,
        rt60_sec=0.30,
        mic_dist_a=1.0,
        mic_dist_b=1.0,
    ),
    "S4_asymmetric": ScenarioConfig(
        name="S4_asymmetric",
        duration_sec=120.0,
        majority_ratio=0.75,
        overlap_ratio=0.08,
        maj_turn_range=(5.0, 12.0),
        min_turn_range=(1.5, 4.0),
        gap_range=(0.25, 0.7),
        snr_db=12.0,
        rt60_sec=0.60,
        mic_dist_a=0.4,
        mic_dist_b=2.8,
    ),
}


def resample_mono(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Convert audio array to float32 mono at target_sr."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1)
    if orig_sr == target_sr or len(arr) == 0:
        return arr

    try:
        from math import gcd
        from scipy.signal import resample_poly

        divisor = gcd(orig_sr, target_sr)
        return resample_poly(arr, target_sr // divisor, orig_sr // divisor).astype(np.float32)
    except ImportError:
        new_len = max(1, int(round(len(arr) * target_sr / orig_sr)))
        x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        return np.interp(x_new, x_old, arr).astype(np.float32)


def trim_silence(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    top_db: float = 35.0,
    frame_ms: float = 20.0,
) -> np.ndarray:
    """Trim leading and trailing low-energy silence to reduce channel boundary leakage."""
    if len(audio) == 0:
        return audio
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-8:
        return audio
    thresh = peak * (10.0 ** (-top_db / 20.0))

    n_frames = max(1, len(audio) // frame_len)
    trimmed_len = n_frames * frame_len
    frames = np.abs(audio[:trimmed_len]).reshape(n_frames, frame_len)
    active = np.where(np.max(frames, axis=1) >= thresh)[0]
    if len(active) == 0:
        return audio
    start_idx = int(active[0] * frame_len)
    end_idx = min(len(audio), int((active[-1] + 1) * frame_len))
    return audio[start_idx:end_idx]


def normalize_rms(audio: np.ndarray, target_dbfs: float = -23.0) -> np.ndarray:
    """Normalize signal RMS energy to target_dbfs."""
    rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))
    target_rms = 10.0 ** (target_dbfs / 20.0)
    scaled = audio * (target_rms / rms)
    max_abs = float(np.max(np.abs(scaled)))
    if max_abs > 0.98:
        scaled = scaled * (0.98 / max_abs)
    return scaled.astype(np.float32)


def apply_room_reverb(
    audio: np.ndarray,
    sr: int,
    rt60_sec: float,
    mic_distance_m: float,
    seed: int,
) -> np.ndarray:
    """Convolve dry audio with a simulated Room Impulse Response (RIR)."""
    if len(audio) == 0 or rt60_sec <= 0.05:
        return audio

    try:
        import pyroomacoustics as pra

        room_dim = [6.0, 5.0, 3.0]
        e_absorption, max_order = pra.inverse_sabine(rt60_sec, room_dim)
        room = pra.ShoeBox(
            room_dim,
            fs=sr,
            materials=pra.Material(e_absorption),
            max_order=min(max_order, 12),
        )
        mic_pos = np.array([[2.0], [2.5], [1.4]])
        src_x = min(5.5, 2.0 + mic_distance_m)
        room.add_microphone_array(mic_pos)
        room.add_source([src_x, 2.5, 1.5], signal=audio)
        room.simulate()
        out = room.mic_array.signals[0, : len(audio)].astype(np.float32)
        return out
    except ImportError:
        # Lightweight fallback RIR: direct path + exponentially decaying diffuse tail
        rng = np.random.default_rng(seed)
        rir_len = max(64, int(sr * min(rt60_sec, 0.8)))
        t = np.arange(rir_len, dtype=np.float32) / sr
        decay = np.exp(-6.9078 * t / max(rt60_sec, 0.1))
        tail = rng.standard_normal(rir_len).astype(np.float32) * decay * 0.12
        rir = tail
        direct_gain = 1.0 / max(0.4, mic_distance_m)
        rir[0] = direct_gain
        rir /= float(np.sqrt(np.sum(np.square(rir)) + 1e-12))
        return np.convolve(audio, rir, mode="full")[: len(audio)].astype(np.float32)


def add_continuous_noise(
    audio: np.ndarray,
    snr_db: float,
    seed: int,
) -> np.ndarray:
    """Add one continuous pink-like ambient noise track across the entire mixture."""
    if len(audio) == 0:
        return audio
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(len(audio)).astype(np.float32)
    # Simple 1st-order low-pass filter to approximate natural room/pink noise
    noise = np.empty_like(white)
    acc = 0.0
    for i, sample in enumerate(white):
        acc = 0.85 * acc + 0.15 * float(sample)
        noise[i] = acc

    sig_power = float(np.mean(np.square(audio)) + 1e-12)
    noise_power = float(np.mean(np.square(noise)) + 1e-12)
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scaled_noise = noise * np.sqrt(target_noise_power / noise_power)
    mixed = audio + scaled_noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def write_wav_pcm16(audio: np.ndarray, path: str | Path, sr: int = TARGET_SR) -> Path:
    """Write mono float32 [-1, 1] array to 16-bit PCM WAV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out_path


def _slice_for_duration(
    clips: Sequence[Tuple[str, np.ndarray]],
    clip_idx: int,
    target_dur: float,
    sr: int,
) -> Tuple[str, np.ndarray, int]:
    """Select and trim/loop a source clip cleanly to match target_dur."""
    utt_id, wav = clips[clip_idx % len(clips)]
    target_samples = max(int(0.4 * sr), int(round(target_dur * sr)))
    if len(wav) >= target_samples:
        seg = wav[:target_samples].copy()
    else:
        repeats = int(np.ceil(target_samples / max(1, len(wav))))
        seg = np.tile(wav, repeats)[:target_samples].copy()

    # Apply 15ms cosine fade-in/out to avoid click artifacts at splice boundaries
    fade = min(int(0.015 * sr), len(seg) // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        seg[:fade] *= ramp
        seg[-fade:] *= ramp[::-1]
    return utt_id, seg, (clip_idx + 1) % len(clips)


def generate_synthetic_mix(
    mix_id: str,
    scenario: ScenarioConfig,
    speaker_a_clips: Sequence[Tuple[str, np.ndarray]],
    speaker_b_clips: Sequence[Tuple[str, np.ndarray]],
    out_wav_path: str | Path,
    out_rttm_path: str | Path,
    out_recipe_path: str | Path,
    seed: int = 42,
    sr: int = TARGET_SR,
) -> dict:
    """Build a deterministic 2-speaker mixture, ground-truth RTTM, and recipe JSON."""
    if not speaker_a_clips or not speaker_b_clips:
        raise ValueError("Both speaker_a_clips and speaker_b_clips must be non-empty.")

    rng = np.random.default_rng(seed)
    total_samples = int(round(scenario.duration_sec * sr))
    track_a = np.zeros(total_samples, dtype=np.float32)
    track_b = np.zeros(total_samples, dtype=np.float32)

    segments_a: List[SpeakerSegment] = []
    segments_b: List[SpeakerSegment] = []
    recipe_events: List[dict] = []

    idx_a = 0
    idx_b = 0
    cursor = 0.35
    turn_count = 0

    while cursor < scenario.duration_sec - 1.2:
        # Decide which speaker takes the next turn to approximate scenario.majority_ratio
        active_a = sum(s.duration for s in segments_a)
        active_b = sum(s.duration for s in segments_b)
        total_active = active_a + active_b
        current_a_share = (active_a / total_active) if total_active > 0 else 0.0

        if current_a_share < scenario.majority_ratio:
            spk = "spk_A"
            dur = float(rng.uniform(*scenario.maj_turn_range))
        else:
            spk = "spk_B"
            dur = float(rng.uniform(*scenario.min_turn_range))

        # Apply overlap on a fraction of turns after the first turn
        if turn_count > 0 and scenario.overlap_ratio > 0.0:
            if rng.random() < min(0.75, scenario.overlap_ratio * 3.0):
                overlap_shift = float(rng.uniform(0.8, min(2.2, dur * 0.6)))
                cursor = max(0.2, cursor - overlap_shift)

        dur = min(dur, scenario.duration_sec - cursor - 0.1)
        if dur < 0.6:
            break

        if spk == "spk_A":
            utt_id, clip_wav, idx_a = _slice_for_duration(speaker_a_clips, idx_a, dur, sr)
            clip_wav = normalize_rms(clip_wav)
            start_idx = int(round(cursor * sr))
            end_idx = min(total_samples, start_idx + len(clip_wav))
            track_a[start_idx:end_idx] += clip_wav[: end_idx - start_idx]
            segments_a.append(SpeakerSegment(cursor, end_idx / sr, "spk_A"))
        else:
            utt_id, clip_wav, idx_b = _slice_for_duration(speaker_b_clips, idx_b, dur, sr)
            clip_wav = normalize_rms(clip_wav)
            start_idx = int(round(cursor * sr))
            end_idx = min(total_samples, start_idx + len(clip_wav))
            track_b[start_idx:end_idx] += clip_wav[: end_idx - start_idx]
            segments_b.append(SpeakerSegment(cursor, end_idx / sr, "spk_B"))

        recipe_events.append(
            {
                "speaker": spk,
                "source_utt_id": utt_id,
                "start_sec": round(cursor, 3),
                "duration_sec": round((end_idx - start_idx) / sr, 3),
            }
        )

        gap = float(rng.uniform(*scenario.gap_range))
        cursor = (end_idx / sr) + gap
        turn_count += 1

    # Simulate shared room acoustics per track, combine, and add continuous noise
    track_a = apply_room_reverb(
        track_a, sr=sr, rt60_sec=scenario.rt60_sec,
        mic_distance_m=scenario.mic_dist_a, seed=seed + 1,
    )
    track_b = apply_room_reverb(
        track_b, sr=sr, rt60_sec=scenario.rt60_sec,
        mic_distance_m=scenario.mic_dist_b, seed=seed + 2,
    )
    mixed = add_continuous_noise(track_a + track_b, snr_db=scenario.snr_db, seed=seed + 3)

    all_segments = merge_adjacent_segments(segments_a, max_gap=0.05) + merge_adjacent_segments(
        segments_b, max_gap=0.05
    )

    write_wav_pcm16(mixed, out_wav_path, sr=sr)
    write_rttm(all_segments, out_rttm_path, file_id=mix_id)

    # Compute exact empirical statistics
    dur_a = sum(s.duration for s in segments_a)
    dur_b = sum(s.duration for s in segments_b)
    overlap_sec = _compute_overlap_seconds(segments_a, segments_b)
    union_speech = dur_a + dur_b - overlap_sec

    recipe_payload = {
        "mix_id": mix_id,
        "scenario": asdict(scenario),
        "seed": seed,
        "sample_rate": sr,
        "actual_speaker_a_sec": round(dur_a, 3),
        "actual_speaker_b_sec": round(dur_b, 3),
        "actual_overlap_sec": round(overlap_sec, 3),
        "actual_overlap_ratio": round(overlap_sec / max(union_speech, 1e-6), 4),
        "actual_majority_share": round(dur_a / max(dur_a + dur_b, 1e-6), 4),
        "events": recipe_events,
    }
    recipe_path = Path(out_recipe_path)
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    recipe_path.write_text(
        json.dumps(recipe_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return recipe_payload


def _compute_overlap_seconds(
    segs_a: Sequence[SpeakerSegment],
    segs_b: Sequence[SpeakerSegment],
) -> float:
    """Calculate exact total overlap duration between two speaker segment lists."""
    overlap = 0.0
    for sa in segs_a:
        for sb in segs_b:
            lo = max(sa.start, sb.start)
            hi = min(sa.end, sb.end)
            if hi > lo:
                overlap += hi - lo
    return overlap
