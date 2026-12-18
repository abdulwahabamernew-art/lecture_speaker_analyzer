"""NIST RTTM read/write utilities and diarization evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List


@dataclass(frozen=True)
class SpeakerSegment:
    """Single speaker activity interval in seconds."""

    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def merge_adjacent_segments(
    segments: Iterable[SpeakerSegment],
    max_gap: float = 0.25,
) -> List[SpeakerSegment]:
    """Merge consecutive segments belonging to the same speaker across tiny pauses."""
    ordered = sorted(
        (s for s in segments if s.duration > 0.0),
        key=lambda s: (s.start, s.end, s.speaker),
    )
    if not ordered:
        return []

    merged: List[SpeakerSegment] = [ordered[0]]
    for seg in ordered[1:]:
        prev = merged[-1]
        if seg.speaker == prev.speaker and seg.start <= prev.end + max_gap:
            merged[-1] = SpeakerSegment(
                start=prev.start,
                end=max(prev.end, seg.end),
                speaker=prev.speaker,
            )
        else:
            merged.append(seg)
    return merged


def write_rttm(
    segments: Iterable[SpeakerSegment],
    output_path: str | Path,
    file_id: str,
    channel: int = 1,
) -> Path:
    """Write speaker segments in NIST 10-field RTTM format."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        (s for s in segments if s.duration > 0.0),
        key=lambda s: (s.start, s.end, s.speaker),
    )
    lines = [
        f"SPEAKER {file_id} {channel} {seg.start:.3f} {seg.duration:.3f} "
        f"<NA> <NA> {seg.speaker} <NA> <NA>\n"
        for seg in ordered
    ]
    path.write_text("".join(lines), encoding="utf-8")
    return path


def read_rttm(rttm_path: str | Path) -> List[SpeakerSegment]:
    """Parse a NIST RTTM file into a sorted list of SpeakerSegment objects."""
    segments: List[SpeakerSegment] = []
    with Path(rttm_path).open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                raise ValueError(f"Malformed RTTM line {line_no} in {rttm_path}: {line}")
            if parts[0] != "SPEAKER":
                continue
            start = float(parts[3])
            duration = float(parts[4])
            speaker = parts[7]
            if duration > 0.0:
                segments.append(
                    SpeakerSegment(start=start, end=start + duration, speaker=speaker)
                )
    return sorted(segments, key=lambda s: (s.start, s.end, s.speaker))


def segments_to_annotation(segments: Iterable[SpeakerSegment], uri: str = "audio"):
    """Convert SpeakerSegment iterable to pyannote.core.Annotation."""
    try:
        from pyannote.core import Annotation, Segment
    except ImportError as exc:
        raise ImportError(
            "pyannote.core is required to convert segments to Annotation. "
            "Install pyannote.metrics / pyannote.core in Colab."
        ) from exc

    annotation = Annotation(uri=uri)
    for seg in segments:
        if seg.duration > 0.0:
            annotation[Segment(seg.start, seg.end)] = seg.speaker
    return annotation


def evaluate_diarization(
    reference_rttm: str | Path,
    hypothesis_rttm: str | Path,
    uri: str = "audio",
) -> dict:
    """Compute strict/collar DER (with component breakdown) and JER via pyannote.metrics."""
    try:
        from pyannote.metrics.diarization import (
            DiarizationErrorRate,
            JaccardErrorRate,
        )
    except ImportError as exc:
        raise ImportError(
            "pyannote.metrics is required for DER/JER scoring. "
            "Run this evaluation in Google Colab or install pyannote.metrics."
        ) from exc

    ref_segs = read_rttm(reference_rttm)
    hyp_segs = read_rttm(hypothesis_rttm)
    ref = segments_to_annotation(ref_segs, uri=uri)
    hyp = segments_to_annotation(hyp_segs, uri=uri)

    strict_metric = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    strict_details = strict_metric(ref, hyp, detailed=True)

    collar_metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)
    collar_details = collar_metric(ref, hyp, detailed=True)

    no_overlap_metric = DiarizationErrorRate(collar=0.25, skip_overlap=True)
    der_no_overlap = float(no_overlap_metric(ref, hyp))

    jer_metric = JaccardErrorRate(collar=0.25, skip_overlap=False)
    jer = float(jer_metric(ref, hyp))

    def _safe_rate(details: dict, key: str) -> float:
        total = details.get("total", 0.0)
        return float(details.get(key, 0.0) / total) if total > 0 else 0.0

    return {
        "der_strict": float(strict_details["diarization error rate"]),
        "der_strict_missed": _safe_rate(strict_details, "missed detection"),
        "der_strict_fa": _safe_rate(strict_details, "false alarm"),
        "der_strict_confusion": _safe_rate(strict_details, "confusion"),
        "der_collar": float(collar_details["diarization error rate"]),
        "der_collar_missed": _safe_rate(collar_details, "missed detection"),
        "der_collar_fa": _safe_rate(collar_details, "false alarm"),
        "der_collar_confusion": _safe_rate(collar_details, "confusion"),
        "der_no_overlap": der_no_overlap,
        "jer": jer,
        "k_true": len({s.speaker for s in ref_segs}),
        "k_pred": len({s.speaker for s in hyp_segs}),
    }
