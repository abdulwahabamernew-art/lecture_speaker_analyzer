"""Offline unit tests for Phase 3 role classification and dialogue analysis."""

import json
import tempfile
import unittest
from pathlib import Path

from src.asr_align import DialogueTurn
from src.dialogue_analyzer import (
    analyze_dialogue,
    export_analysis_json,
    export_analysis_markdown,
)
from src.role_classifier import (
    ROLE_STUDENT,
    ROLE_TEACHER,
    classify_dialogue_roles,
    evaluate_role_predictions,
)


class TestPhase3Core(unittest.TestCase):
    def test_role_classification_and_reversal(self) -> None:
        # Standard lecture: teacher speaks longer and explains
        std_turns = [
            DialogueTurn(0.0, 14.0, "SPEAKER_00", "أولاً لاحظ المعادلة، الخطوة الأولى هي حساب المتوسط."),
            DialogueTurn(14.5, 16.0, "SPEAKER_01", "دكتور ممكن تعيد هذه الخطوة؟"),
            DialogueTurn(16.5, 28.0, "SPEAKER_00", "باختصار السبب هو التباين، دعنا نأخذ مثالاً."),
        ]
        role_map, _ = classify_dialogue_roles(std_turns, mode="multimodal_fused")
        self.assertEqual(role_map["SPEAKER_00"], ROLE_TEACHER)
        self.assertEqual(role_map["SPEAKER_01"], ROLE_STUDENT)

        # Role reversal: student presents for longer, but teacher uses instructional cues
        rev_turns = [
            DialogueTurn(0.0, 2.0, "SPEAKER_00", "ممتاز، تفضل اشرح لنا باختصار."),
            DialogueTurn(2.5, 22.0, "SPEAKER_01", "قمت بتجربة النموذج، هل هذا واضح؟"),
            DialogueTurn(22.5, 25.0, "SPEAKER_00", "لاحظ أن النتيجة ممتازة، لكن لماذا اخترت هذا؟"),
            DialogueTurn(25.5, 40.0, "SPEAKER_01", "أستاذ اخترته لقياس الأقلية، هل تقصد معيار JER؟"),
        ]
        rev_temp, _ = classify_dialogue_roles(rev_turns, mode="temporal_only")
        rev_text, _ = classify_dialogue_roles(rev_turns, mode="text_only")
        self.assertEqual(rev_temp["SPEAKER_01"], ROLE_TEACHER)  # temporal-only is fooled
        self.assertEqual(rev_text["SPEAKER_00"], ROLE_TEACHER)  # text-only gets it right

    def test_role_metrics_accuracy_and_macro_f1(self) -> None:
        m = evaluate_role_predictions(
            [ROLE_TEACHER, ROLE_STUDENT, ROLE_TEACHER, ROLE_STUDENT],
            [ROLE_TEACHER, ROLE_STUDENT, ROLE_STUDENT, ROLE_STUDENT],
        )
        self.assertAlmostEqual(m["accuracy"], 0.75, places=4)
        self.assertGreater(m["macro_f1"], 0.65)

    def test_dialogue_analyzer_and_exports(self) -> None:
        turns = [
            DialogueTurn(0.0, 10.0, "SPEAKER_00", "أولاً لاحظ أن المعادلة خطية، باختصار النتيجة ثابتة."),
            DialogueTurn(10.5, 12.5, "SPEAKER_01", "دكتور هل تتغير النتيجة إذا زاد الضجيج؟"),
        ]
        report = analyze_dialogue(turns)
        self.assertEqual(report["total_turns"], 2)
        self.assertEqual(len(report["questions"]), 1)
        self.assertEqual(len(report["key_explanations"]), 1)

        with tempfile.TemporaryDirectory() as tmp:
            j_p = export_analysis_json(report, Path(tmp) / "report.json")
            m_p = export_analysis_markdown(report, Path(tmp) / "report.md")
            self.assertTrue(j_p.exists())
            self.assertTrue(m_p.exists())
            self.assertIn("أبرز الأسئلة", m_p.read_text(encoding="utf-8"))

    def test_phase3_colab_notebook_valid_json(self) -> None:
        data = json.loads(Path("notebooks/phase3_roles_colab.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        self.assertGreaterEqual(len(data["cells"]), 3)


if __name__ == "__main__":
    unittest.main()
