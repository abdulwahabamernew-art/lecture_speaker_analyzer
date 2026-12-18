"""Interpretable speaker-level dialogue role classification and ablation evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

from src.asr_align import DialogueTurn

ROLE_TEACHER = "أستاذ / محاور"
ROLE_STUDENT = "طالب / ضيف"

_INQUIRY_PATTERNS = (
    "؟",
    "?",
    "هل ",
    "لماذا",
    "كيف ",
    "متى ",
    "أين ",
    "اين ",
    "ما هو",
    "ما هي",
    "ممكن ",
    "لو سمحت",
    "قصدك",
    "يعني ",
    "معلش",
    "دكتور",
    "استاذ",
    "أستاذ",
)

_INSTRUCTIONAL_PATTERNS = (
    "لاحظ",
    "الخطوة",
    "المعادلة",
    "باختصار",
    "أولاً",
    "اولا",
    "ثانياً",
    "ثانيا",
    "السبب",
    "النتيجة",
    "بالتالي",
    "مثال",
    "تعريف",
    "ممتاز",
    "صحيح",
    "دعنا",
    "خلينا",
    "نستنتج",
)


@dataclass(frozen=True)
class SpeakerRoleFeatures:
    """Aggregated temporal and lexical features for one speaker across a dialogue."""

    speaker: str
    turn_count: int
    speaking_time_sec: float
    speaking_ratio: float
    mean_turn_sec: float
    word_count: int
    mean_words_per_turn: float
    inquiry_rate: float
    instructional_rate: float


def extract_speaker_features(turns: Sequence[DialogueTurn]) -> Dict[str, SpeakerRoleFeatures]:
    """Compute speaker-level temporal and pragmatic cues from dialogue turns."""
    grouped: Dict[str, List[DialogueTurn]] = {}
    for t in turns:
        grouped.setdefault(t.speaker, []).append(t)

    total_speech_sec = sum(max(0.0, t.end - t.start) for t in turns)
    features: Dict[str, SpeakerRoleFeatures] = {}

    for spk, spk_turns in grouped.items():
        n_turns = len(spk_turns)
        spk_sec = sum(max(0.0, t.end - t.start) for t in spk_turns)
        words_per_turn = [len(t.text.split()) for t in spk_turns]
        total_words = sum(words_per_turn)

        inquiry_hits = sum(
            1 for t in spk_turns if any(pat in t.text for pat in _INQUIRY_PATTERNS)
        )
        instr_hits = sum(
            1 for t in spk_turns if any(pat in t.text for pat in _INSTRUCTIONAL_PATTERNS)
        )

        features[spk] = SpeakerRoleFeatures(
            speaker=spk,
            turn_count=n_turns,
            speaking_time_sec=round(spk_sec, 3),
            speaking_ratio=round(spk_sec / max(total_speech_sec, 1e-6), 4),
            mean_turn_sec=round(spk_sec / max(n_turns, 1), 3),
            word_count=total_words,
            mean_words_per_turn=round(total_words / max(n_turns, 1), 2),
            inquiry_rate=round(inquiry_hits / max(n_turns, 1), 4),
            instructional_rate=round(instr_hits / max(n_turns, 1), 4),
        )
    return features


def _score_speaker(feat: SpeakerRoleFeatures, mode: str) -> float:
    """Compute an interpretable leadership/instructional score for role assignment."""
    temporal_score = 0.6 * feat.speaking_ratio + 0.4 * min(1.0, feat.mean_turn_sec / 15.0)
    text_score = feat.instructional_rate - 0.8 * feat.inquiry_rate

    if mode == "temporal_only":
        return temporal_score
    if mode == "text_only":
        return text_score
    if mode == "multimodal_fused":
        return 0.45 * temporal_score + 0.55 * text_score
    raise ValueError(f"Unknown mode: {mode}. Use 'temporal_only', 'text_only', or 'multimodal_fused'.")


def classify_dialogue_roles(
    turns: Sequence[DialogueTurn],
    mode: str = "multimodal_fused",
    teacher_label: str = ROLE_TEACHER,
    student_label: str = ROLE_STUDENT,
) -> Tuple[Dict[str, str], Dict[str, SpeakerRoleFeatures]]:
    """Assign functional roles to speakers in a 2-speaker dialogue."""
    feats = extract_speaker_features(turns)
    if not feats:
        return {}, {}
    if len(feats) == 1:
        only_spk = next(iter(feats))
        return {only_spk: teacher_label}, feats

    ranked = sorted(
        feats.values(),
        key=lambda f: (_score_speaker(f, mode), f.speaking_time_sec),
        reverse=True,
    )
    role_map: Dict[str, str] = {ranked[0].speaker: teacher_label}
    for f in ranked[1:]:
        role_map[f.speaker] = student_label
    return role_map, feats


def evaluate_role_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> Dict[str, float]:
    """Compute Accuracy and Macro-F1 without external dependencies."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if not y_true:
        return {"accuracy": 0.0, "macro_f1": 0.0}

    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    accuracy = correct / len(y_true)

    labels = sorted(set(y_true) | set(y_pred))
    f1_scores: List[float] = []
    for lbl in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp == lbl)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != lbl and yp == lbl)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_scores.append(f1)

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(sum(f1_scores) / len(f1_scores), 4),
    }
