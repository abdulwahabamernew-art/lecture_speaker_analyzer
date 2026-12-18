"""Offline end-to-end orchestration test for src/pipeline.py."""

import tempfile
import unittest
from pathlib import Path

from src.asr_align import WordToken
from src.pipeline import analyze_audio_file
from src.rttm_utils import SpeakerSegment


class TestPhase4Pipeline(unittest.TestCase):
    def test_analyze_audio_file_end_to_end_mocked(self) -> None:
        def fake_diarize(_wav: Path, _rttm: Path, _fid: str):
            return [
                SpeakerSegment(0.0, 12.0, "SPEAKER_00"),
                SpeakerSegment(12.5, 14.5, "SPEAKER_01"),
            ]

        def fake_transcribe(_wav: Path):
            words = [
                WordToken(0.5, 1.2, "أولاً"),
                WordToken(1.3, 2.0, "لاحظ"),
                WordToken(2.1, 3.0, "المعادلة"),
                WordToken(12.7, 13.3, "دكتور"),
                WordToken(13.4, 14.2, "ممكن؟"),
            ]
            return "أولاً لاحظ المعادلة دكتور ممكن؟", words

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run_01"
            dummy_wav = Path(tmp) / "lecture.wav"
            dummy_wav.write_bytes(b"")

            report = analyze_audio_file(
                audio_path=dummy_wav,
                output_dir=out_dir,
                diarize_fn=fake_diarize,
                transcribe_fn=fake_transcribe,
            )
            self.assertEqual(report["total_turns"], 2)
            self.assertTrue((out_dir / "dialogue.json").exists())
            self.assertTrue((out_dir / "dialogue.md").exists())
            self.assertTrue((out_dir / "analysis_report.json").exists())
            self.assertTrue((out_dir / "analysis_report.md").exists())


if __name__ == "__main__":
    unittest.main()
