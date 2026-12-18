"""ASR transcription (Faster-Whisper) and word-to-speaker alignment utilities."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.rttm_utils import SpeakerSegment


@dataclass(frozen=True)
class WordToken:
    """Single transcribed word with start/end timestamps in seconds."""

    start: float
    end: float
    word: str
    probability: float = 1.0


@dataclass(frozen=True)
class AttributedWord:
    """Word token linked to a speaker label."""

    start: float
    end: float
    word: str
    speaker: str
    probability: float = 1.0


@dataclass(frozen=True)
class DialogueTurn:
    """Merged speaker turn containing ordered Arabic text."""

    start: float
    end: float
    speaker: str
    text: str


def _overlap_duration(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _segment_distance(w_mid: float, seg: SpeakerSegment) -> float:
    if seg.start <= w_mid <= seg.end:
        return 0.0
    return min(abs(w_mid - seg.start), abs(w_mid - seg.end))


def assign_words_to_speakers(
    words: Sequence[WordToken],
    speaker_segments: Sequence[SpeakerSegment],
    max_nearest_gap: float = 0.50,
    unknown_label: str = "UNKNOWN",
) -> List[AttributedWord]:
    """Assign each word to the speaker with largest temporal overlap (or nearest within gap)."""
    if not words:
        return []
    if not speaker_segments:
        return [
            AttributedWord(w.start, w.end, w.word, unknown_label, w.probability)
            for w in words
        ]

    attributed: List[AttributedWord] = []
    for w in words:
        best_spk = unknown_label
        best_overlap = 0.0
        for seg in speaker_segments:
            ov = _overlap_duration(w.start, w.end, seg.start, seg.end)
            if ov > best_overlap:
                best_overlap = ov
                best_spk = seg.speaker

        if best_overlap <= 0.0:
            w_mid = 0.5 * (w.start + w.end)
            nearest = min(speaker_segments, key=lambda s: _segment_distance(w_mid, s))
            if _segment_distance(w_mid, nearest) <= max_nearest_gap:
                best_spk = nearest.speaker

        attributed.append(
            AttributedWord(
                start=w.start,
                end=w.end,
                word=w.word.strip(),
                speaker=best_spk,
                probability=w.probability,
            )
        )
    return attributed


def merge_words_into_turns(
    attributed_words: Iterable[AttributedWord],
    max_pause_sec: float = 1.2,
) -> List[DialogueTurn]:
    """Group consecutive words from the same speaker into readable dialogue turns."""
    turns: List[DialogueTurn] = []
    cur_spk: Optional[str] = None
    cur_start: float = 0.0
    cur_end: float = 0.0
    cur_words: List[str] = []

    for aw in attributed_words:
        if not aw.word:
            continue
        same_speaker = aw.speaker == cur_spk
        small_pause = (aw.start - cur_end) <= max_pause_sec
        if cur_spk is not None and same_speaker and small_pause:
            cur_end = max(cur_end, aw.end)
            cur_words.append(aw.word)
        else:
            if cur_spk is not None and cur_words:
                turns.append(DialogueTurn(cur_start, cur_end, cur_spk, " ".join(cur_words)))
            cur_spk = aw.speaker
            cur_start = aw.start
            cur_end = aw.end
            cur_words = [aw.word]

    if cur_spk is not None and cur_words:
        turns.append(DialogueTurn(cur_start, cur_end, cur_spk, " ".join(cur_words)))
    return turns


def turns_to_speaker_text(turns: Iterable[DialogueTurn]) -> Dict[str, str]:
    """Concatenate all turns per speaker for cpWER evaluation."""
    grouped: Dict[str, List[str]] = {}
    for turn in turns:
        grouped.setdefault(turn.speaker, []).append(turn.text)
    return {spk: " ".join(texts) for spk, texts in grouped.items()}


def _load_wav_float32_mono(wav_path: str | Path) -> np.ndarray:
    """Load a 16-bit PCM WAV file into a 1D float32 array in [-1.0, 1.0]."""
    import wave
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return arr


def _preload_cuda12_libs() -> None:
    """Best-effort preload of pip-installed CUDA 12 cuBLAS/cuDNN for CTranslate2."""
    import ctypes
    import importlib.util

    for pkg, libs in [
        ("nvidia.cublas", ("libcublas.so.12", "libcublasLt.so.12")),
        ("nvidia.cudnn", ("libcudnn_ops.so.9", "libcudnn_cnn.so.9", "libcudnn.so.9")),
    ]:
        spec = importlib.util.find_spec(pkg)
        if not spec or not spec.submodule_search_locations:
            continue
        lib_dir = Path(spec.submodule_search_locations[0]) / "lib"
        for lib_name in libs:
            candidate = lib_dir / lib_name
            if candidate.exists():
                try:
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def transcribe_faster_whisper(
    wav_path: str | Path,
    model_size: str = "large-v3-turbo",
    language: str = "ar",
    device: Optional[str] = None,
    beam_size: int = 5,
) -> Tuple[str, List[WordToken]]:
    """Run Faster-Whisper with word-level DTW timestamps."""
    import torch
    from faster_whisper import WhisperModel

    run_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    compute_type = "float16" if run_device == "cuda" else "int8"

    if run_device == "cuda":
        _preload_cuda12_libs()

    # Pass a float32 numpy array directly to bypass PyAV decode_audio version mismatches
    audio_arr = _load_wav_float32_mono(wav_path)

    def _run_transcribe(dev: str, ctype: str):
        model = WhisperModel(model_size, device=dev, compute_type=ctype)
        segs, _ = model.transcribe(
            audio_arr,
            language=language,
            beam_size=beam_size,
            word_timestamps=True,
            vad_filter=False,
        )
        return list(segs)

    try:
        segments = _run_transcribe(run_device, compute_type)
    except RuntimeError as exc:
        if run_device == "cuda" and "libcublas" in str(exc):
            print("CUDA 12 libcublas unavailable for CTranslate2; falling back to CPU int8...")
            segments = _run_transcribe("cpu", "int8")
        else:
            raise

    words: List[WordToken] = []
    texts: List[str] = []
    for seg in segments:
        texts.append(seg.text.strip())
        if seg.words:
            for w in seg.words:
                tok = w.word.strip()
                if tok:
                    words.append(
                        WordToken(
                            start=float(w.start),
                            end=float(w.end),
                            word=tok,
                            probability=float(getattr(w, "probability", 1.0)),
                        )
                    )
    return " ".join(t for t in texts if t), words


def export_dialogue_json(turns: Sequence[DialogueTurn], out_path: str | Path) -> Path:
    """Save dialogue turns to a structured JSON file."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(t) for t in turns]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def export_dialogue_markdown(
    turns: Sequence[DialogueTurn],
    out_path: str | Path,
    title: str = "تفريغ الحوار المنسوب للمتحدثين",
) -> Path:
    """Save dialogue turns to a human-readable Arabic Markdown transcript."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}\n"]
    for t in turns:
        lines.append(f"- **[{t.start:06.2f}s → {t.end:06.2f}s] {t.speaker}:** {t.text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
