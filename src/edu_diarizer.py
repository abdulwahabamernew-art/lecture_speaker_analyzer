"""Educational modular speaker diarization pipeline:
Silero VAD -> Sliding Sub-Windows -> ECAPA-TDNN Embeddings -> Cosine Similarity -> AHC / Spectral Clustering.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.rttm_utils import SpeakerSegment, merge_adjacent_segments, write_rttm


def build_sliding_windows(
    vad_segments: Sequence[Tuple[float, float]],
    window_sec: float = 1.5,
    step_sec: float = 0.5,
    min_window_sec: float = 0.6,
) -> List[Tuple[float, float]]:
    """Split each VAD speech segment into overlapping sub-windows.

    Without sub-segmentation, a single long VAD segment containing two speakers
    separated by a short pause (<200ms) could never be split by clustering.
    """
    windows: List[Tuple[float, float]] = []
    for start, end in vad_segments:
        dur = end - start
        if dur < min_window_sec:
            continue
        if dur <= window_sec:
            windows.append((start, end))
            continue

        cur = start
        while cur + window_sec <= end + 1e-6:
            windows.append((cur, min(end, cur + window_sec)))
            cur += step_sec
        if windows and windows[-1][1] < end - 0.15:
            tail_start = max(start, end - window_sec)
            if end - tail_start >= min_window_sec:
                windows.append((tail_start, end))
    return windows


def l2_normalize_rows(embeddings: np.ndarray) -> np.ndarray:
    """Project each embedding vector onto the unit hypersphere."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return embeddings / norms


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity S_ij = <e_i, e_j> / (||e_i|| ||e_j||)."""
    normed = l2_normalize_rows(embeddings)
    sim = normed @ normed.T
    return np.clip(sim, -1.0, 1.0)


def estimate_num_speakers_eigengap(
    similarity_matrix: np.ndarray,
    min_k: int = 1,
    max_k: int = 6,
) -> int:
    """Estimate speaker count via normalized Laplacian eigengap heuristic."""
    n = similarity_matrix.shape[0]
    if n <= 1:
        return 1
    max_k = min(max_k, n)
    affinity = np.maximum(0.0, similarity_matrix)
    np.fill_diagonal(affinity, 0.0)

    deg = np.sum(affinity, axis=1)
    inv_sqrt_deg = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    d_mat = np.diag(inv_sqrt_deg)
    laplacian = np.eye(n) - d_mat @ affinity @ d_mat

    eigvals = np.linalg.eigvalsh(laplacian)
    eigvals = np.sort(np.real(eigvals))
    if max_k <= min_k:
        return min_k

    # Look for the largest spectral gap between consecutive eigenvalues
    gaps = np.diff(eigvals[: max_k + 1])
    best_k = int(np.argmax(gaps[min_k - 1 : max_k]) + min_k)
    return max(min_k, min(best_k, max_k))


def cluster_embeddings(
    embeddings: np.ndarray,
    method: str = "ahc",
    num_speakers: Optional[int] = None,
    cosine_threshold: float = 0.65,
    max_speakers: int = 6,
) -> np.ndarray:
    """Cluster window-level speaker embeddings using AHC or Spectral Clustering."""
    n = len(embeddings)
    if n == 0:
        return np.array([], dtype=int)
    if n == 1:
        return np.array([0], dtype=int)

    sim = cosine_similarity_matrix(embeddings)
    dist = np.maximum(0.0, 1.0 - sim)

    from sklearn.cluster import AgglomerativeClustering, SpectralClustering

    if method == "ahc":
        if num_speakers is not None:
            model = AgglomerativeClustering(
                n_clusters=min(num_speakers, n),
                metric="precomputed",
                linkage="average",
            )
        else:
            model = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=1.0 - cosine_threshold,
                metric="precomputed",
                linkage="average",
            )
        return model.fit_predict(dist)

    if method == "spectral":
        k = (
            min(num_speakers, n)
            if num_speakers is not None
            else estimate_num_speakers_eigengap(sim, min_k=1, max_k=max_speakers)
        )
        if k <= 1:
            return np.zeros(n, dtype=int)
        affinity = np.maximum(0.0, sim)
        model = SpectralClustering(
            n_clusters=k,
            affinity="precomputed",
            assign_labels="kmeans",
            random_state=42,
        )
        return model.fit_predict(affinity)

    raise ValueError(f"Unsupported clustering method: {method}. Choose 'ahc' or 'spectral'.")


def windows_to_segments(
    windows: Sequence[Tuple[float, float]],
    labels: Sequence[int],
    grid_res_sec: float = 0.05,
    max_gap_sec: float = 0.25,
) -> List[SpeakerSegment]:
    """Convert overlapping clustered sub-windows into clean non-overlapping speaker turns."""
    if not windows:
        return []
    max_end = max(end for _, end in windows)
    n_bins = max(1, int(np.ceil(max_end / grid_res_sec)))
    unique_labels = sorted(set(int(lbl) for lbl in labels))
    label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}

    votes = np.zeros((n_bins, len(unique_labels)), dtype=int)
    for (start, end), lbl in zip(windows, labels):
        lo = max(0, int(np.floor(start / grid_res_sec)))
        hi = min(n_bins, int(np.ceil(end / grid_res_sec)))
        votes[lo:hi, label_to_idx[int(lbl)]] += 1

    raw_segments: List[SpeakerSegment] = []
    cur_label: Optional[int] = None
    cur_start: float = 0.0

    for b in range(n_bins):
        if votes[b].sum() == 0:
            if cur_label is not None:
                raw_segments.append(
                    SpeakerSegment(cur_start, b * grid_res_sec, f"SPEAKER_{cur_label:02d}")
                )
                cur_label = None
            continue
        winner = unique_labels[int(np.argmax(votes[b]))]
        if cur_label is None:
            cur_label = winner
            cur_start = b * grid_res_sec
        elif winner != cur_label:
            raw_segments.append(
                SpeakerSegment(cur_start, b * grid_res_sec, f"SPEAKER_{cur_label:02d}")
            )
            cur_label = winner
            cur_start = b * grid_res_sec

    if cur_label is not None:
        raw_segments.append(
            SpeakerSegment(cur_start, n_bins * grid_res_sec, f"SPEAKER_{cur_label:02d}")
        )
    return merge_adjacent_segments(raw_segments, max_gap=max_gap_sec)


def _read_wav_mono_16k(wav_path: str | Path) -> Tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file into float32 array."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return arr, sr


def detect_speech_silero(wav_path: str | Path) -> List[Tuple[float, float]]:
    """Run Silero VAD on a 16kHz WAV file and return (start_sec, end_sec) intervals."""
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    audio, sr = _read_wav_mono_16k(wav_path)
    model = load_silero_vad()
    timestamps = get_speech_timestamps(
        torch.from_numpy(audio),
        model,
        sampling_rate=sr,
        return_seconds=True,
    )
    return [(float(t["start"]), float(t["end"])) for t in timestamps]


def extract_ecapa_embeddings(
    wav_path: str | Path,
    windows: Sequence[Tuple[float, float]],
    device: Optional[str] = None,
) -> np.ndarray:
    """Extract L2-normalized ECAPA-TDNN embeddings for each speech sub-window."""
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    run_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        run_opts={"device": run_device},
    )
    audio, sr = _read_wav_mono_16k(wav_path)

    embs: List[np.ndarray] = []
    for start, end in windows:
        lo = max(0, int(round(start * sr)))
        hi = min(len(audio), int(round(end * sr)))
        chunk = torch.from_numpy(audio[lo:hi]).unsqueeze(0).to(run_device)
        with torch.no_grad():
            vec = classifier.encode_batch(chunk).squeeze().detach().cpu().numpy()
        embs.append(vec.astype(np.float32))
    return l2_normalize_rows(np.vstack(embs)) if embs else np.empty((0, 192), dtype=np.float32)


def run_educational_diarization(
    wav_path: str | Path,
    out_rttm_path: str | Path,
    file_id: str,
    method: str = "ahc",
    num_speakers: Optional[int] = None,
    cosine_threshold: float = 0.65,
    window_sec: float = 1.5,
    step_sec: float = 0.5,
) -> Dict[str, object]:
    """Run full educational diarization pipeline and export RTTM."""
    vad_segs = detect_speech_silero(wav_path)
    windows = build_sliding_windows(vad_segs, window_sec=window_sec, step_sec=step_sec)
    if not windows:
        write_rttm([], out_rttm_path, file_id=file_id)
        return {"num_windows": 0, "num_segments": 0, "k_pred": 0}

    embeddings = extract_ecapa_embeddings(wav_path, windows)
    labels = cluster_embeddings(
        embeddings,
        method=method,
        num_speakers=num_speakers,
        cosine_threshold=cosine_threshold,
    )
    segments = windows_to_segments(windows, labels)
    write_rttm(segments, out_rttm_path, file_id=file_id)
    return {
        "num_windows": len(windows),
        "num_segments": len(segments),
        "k_pred": len({s.speaker for s in segments}),
    }
