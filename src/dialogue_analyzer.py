"""Dialogue content analysis and structured Arabic report generation."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from src.asr_align import DialogueTurn
from src.role_classifier import (
    _INQUIRY_PATTERNS,
    _INSTRUCTIONAL_PATTERNS,
    classify_dialogue_roles,
)


def _is_question(text: str) -> bool:
    return any(pat in text for pat in _INQUIRY_PATTERNS)


def _instructional_hits(text: str) -> int:
    return sum(1 for pat in _INSTRUCTIONAL_PATTERNS if pat in text)


def analyze_dialogue(
    turns: Sequence[DialogueTurn],
    role_map: Optional[Dict[str, str]] = None,
    top_n: int = 5,
) -> dict:
    """Summarize speaker participation, questions, and key explanations."""
    if role_map is None:
        role_map, feats = classify_dialogue_roles(turns)
    else:
        _, feats = classify_dialogue_roles(turns)

    questions = [
        {
            "start": t.start,
            "end": t.end,
            "speaker": t.speaker,
            "role": role_map.get(t.speaker, t.speaker),
            "text": t.text,
        }
        for t in turns
        if _is_question(t.text)
    ]

    explanations = sorted(
        (
            {
                "start": t.start,
                "end": t.end,
                "speaker": t.speaker,
                "role": role_map.get(t.speaker, t.speaker),
                "text": t.text,
                "score": _instructional_hits(t.text) * 10 + len(t.text.split()),
            }
            for t in turns
            if not _is_question(t.text)
        ),
        key=lambda item: item["score"],
        reverse=True,
    )[:top_n]

    speaker_stats = {
        spk: {
            "role": role_map.get(spk, spk),
            **asdict(feat),
        }
        for spk, feat in feats.items()
    }

    labeled_turns = [
        {
            "start": t.start,
            "end": t.end,
            "speaker": t.speaker,
            "role": role_map.get(t.speaker, t.speaker),
            "text": t.text,
        }
        for t in turns
    ]

    return {
        "total_turns": len(turns),
        "speaker_stats": speaker_stats,
        "questions": questions[:top_n],
        "key_explanations": explanations,
        "labeled_turns": labeled_turns,
    }


def export_analysis_json(report: dict, out_path: str | Path) -> Path:
    """Save dialogue analysis report as JSON."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def export_analysis_markdown(
    report: dict,
    out_path: str | Path,
    title: str = "تقرير تحليل الحوار والأدوار",
) -> Path:
    """Render a clean human-readable Arabic Markdown report."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [f"# {title}\n", "## إحصائيات المتحدثين والأدوار\n"]

    for spk, st in report.get("speaker_stats", {}).items():
        pct = st["speaking_ratio"] * 100.0
        lines.append(
            f"- **{spk} ({st['role']}):** "
            f"نسبة الحديث `{pct:.1f}%` ({st['speaking_time_sec']:.1f}s) | "
            f"عدد المداخلات: `{st['turn_count']}` | "
            f"متوسط المداخلة: `{st['mean_turn_sec']:.1f}s`"
        )

    lines.append("\n## أبرز الأسئلة والاستفسارات\n")
    if report.get("questions"):
        for q in report["questions"]:
            lines.append(f"- **[{q['start']:06.2f}s] {q['role']}:** {q['text']}")
    else:
        lines.append("- لم تُرصد أسئلة صريحة.")

    lines.append("\n## أهم فقرات الشرح\n")
    if report.get("key_explanations"):
        for ex in report["key_explanations"]:
            lines.append(f"- **[{ex['start']:06.2f}s] {ex['role']}:** {ex['text']}")
    else:
        lines.append("- لا توجد فقرات شرح كافية.")

    lines.append("\n## النص الكامل بالأدوار\n")
    for t in report.get("labeled_turns", []):
        lines.append(f"- **[{t['start']:06.2f}s → {t['end']:06.2f}s] {t['role']}:** {t['text']}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
