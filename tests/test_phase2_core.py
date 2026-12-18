"""Offline unit tests for Phase 2 Arabic normalization, WER/cpWER, and word alignment."""

import json
import tempfile
import unittest
from pathlib import Path

from src.arabic_norm import compute_cer, compute_cpwer, compute_wer, normalize_arabic
from src.asr_align import (
    WordToken,
    assign_words_to_speakers,
    export_dialogue_json,
    export_dialogue_markdown,
    merge_words_into_turns,
    turns_to_speaker_text,
)
from src.rttm_utils import SpeakerSegment


class TestPhase2Core(unittest.TestCase):
    def test_arabic_normalization_and_wer(self) -> None:
        raw_ref = "أَهْلاً بِكُمْ فِي الدَّرْسِ ١، يَا أُسْتَاذُ!"
        raw_hyp = "اهلا بكم في الدرس 1 يا استاذ"
        self.assertEqual(normalize_arabic(raw_ref), "اهلا بكم في الدرس 1 يا استاذ")
        self.assertGreater(compute_wer(raw_ref, raw_hyp, normalize=False), 0.5)
        self.assertEqual(compute_wer(raw_ref, raw_hyp, normalize=True), 0.0)
        self.assertEqual(compute_cer(raw_ref, raw_hyp, normalize=True), 0.0)

    def test_cpwer_permutation_and_attribution_error(self) -> None:
        ref = {"spk_A": "مرحبا يا طالب", "spk_B": "اهلا دكتور"}
        # Permuted speaker labels should still yield cpWER = 0.0
        hyp_ok = {"SPEAKER_01": "اهلا دكتور", "SPEAKER_00": "مرحبا يا طالب"}
        self.assertEqual(compute_cpwer(ref, hyp_ok), 0.0)

        # Misattributing a word to the wrong speaker must penalize cpWER
        hyp_bad = {"SPEAKER_01": "دكتور", "SPEAKER_00": "مرحبا يا طالب اهلا"}
        self.assertGreater(compute_cpwer(ref, hyp_bad), 0.0)

    def test_word_alignment_and_export(self) -> None:
        segs = [
            SpeakerSegment(0.0, 2.0, "SPEAKER_00"),
            SpeakerSegment(2.3, 4.0, "SPEAKER_01"),
        ]
        words = [
            WordToken(0.1, 0.5, "مرحبا"),
            WordToken(0.6, 1.0, "بكم"),
            WordToken(2.4, 2.9, "شكرا"),
            WordToken(3.0, 3.4, "جزيلا"),
        ]
        attributed = assign_words_to_speakers(words, segs)
        turns = merge_words_into_turns(attributed)
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0].speaker, "SPEAKER_00")
        self.assertEqual(turns[0].text, "مرحبا بكم")
        self.assertEqual(turns[1].speaker, "SPEAKER_01")
        self.assertEqual(turns[1].text, "شكرا جزيلا")

        spk_text = turns_to_speaker_text(turns)
        self.assertEqual(spk_text["SPEAKER_00"], "مرحبا بكم")

        with tempfile.TemporaryDirectory() as tmp:
            j_path = export_dialogue_json(turns, Path(tmp) / "out.json")
            m_path = export_dialogue_markdown(turns, Path(tmp) / "out.md")
            self.assertTrue(j_path.exists())
            self.assertTrue(m_path.exists())
            self.assertIn("SPEAKER_00", m_path.read_text(encoding="utf-8"))

    def test_phase2_colab_notebook_valid_json(self) -> None:
        data = json.loads(Path("notebooks/phase2_asr_colab.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        self.assertGreaterEqual(len(data["cells"]), 6)


if __name__ == "__main__":
    unittest.main()
