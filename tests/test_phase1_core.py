"""Offline unit tests for Phase 1 core modules (no GPU or downloads required)."""

import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from src.edu_diarizer import (
    build_sliding_windows,
    cosine_similarity_matrix,
    estimate_num_speakers_eigengap,
    windows_to_segments,
)
from src.rttm_utils import SpeakerSegment, merge_adjacent_segments, read_rttm, write_rttm
from src.synthetic_mixer import SCENARIO_PRESETS, TARGET_SR, generate_synthetic_mix


def _make_tone(freq_hz: float, duration_sec: float = 4.0, sr: int = TARGET_SR) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    return 0.25 * np.sin(2.0 * np.pi * freq_hz * t).astype(np.float32)


class TestPhase1Core(unittest.TestCase):
    def test_rttm_roundtrip_and_merge(self) -> None:
        segs = [
            SpeakerSegment(0.0, 2.0, "spk_A"),
            SpeakerSegment(2.1, 4.0, "spk_A"),
            SpeakerSegment(4.5, 6.0, "spk_B"),
        ]
        merged = merge_adjacent_segments(segs, max_gap=0.25)
        self.assertEqual(len(merged), 2)
        self.assertAlmostEqual(merged[0].end, 4.0, places=3)

        with tempfile.TemporaryDirectory() as tmp:
            rttm_path = Path(tmp) / "sample.rttm"
            write_rttm(merged, rttm_path, file_id="test_mix")
            lines = rttm_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(len(lines[0].split()), 10)
            parsed = read_rttm(rttm_path)
            self.assertEqual(len(parsed), 2)
            self.assertEqual(parsed[0].speaker, "spk_A")
            self.assertAlmostEqual(parsed[0].duration, 4.0, places=3)

    def test_synthetic_mixer_scenarios(self) -> None:
        clips_a = [(f"a_{i}", _make_tone(220.0 + i * 5)) for i in range(4)]
        clips_b = [(f"b_{i}", _make_tone(440.0 + i * 5)) for i in range(4)]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for sc_name in ("S1_clean", "S2_overlap", "S3_imbalanced"):
                wav_p = tmp_dir / f"{sc_name}.wav"
                rttm_p = tmp_dir / f"{sc_name}.rttm"
                rec_p = tmp_dir / f"{sc_name}_recipe.json"
                meta = generate_synthetic_mix(
                    mix_id=sc_name,
                    scenario=SCENARIO_PRESETS[sc_name],
                    speaker_a_clips=clips_a,
                    speaker_b_clips=clips_b,
                    out_wav_path=wav_p,
                    out_rttm_path=rttm_p,
                    out_recipe_path=rec_p,
                    seed=42,
                )
                self.assertTrue(wav_p.exists())
                self.assertTrue(rttm_p.exists())
                self.assertTrue(rec_p.exists())

                with wave.open(str(wav_p), "rb") as wf:
                    self.assertEqual(wf.getframerate(), TARGET_SR)
                    self.assertEqual(wf.getnchannels(), 1)
                    self.assertEqual(wf.getsampwidth(), 2)

                if sc_name == "S1_clean":
                    self.assertEqual(meta["actual_overlap_sec"], 0.0)
                elif sc_name == "S2_overlap":
                    self.assertGreater(meta["actual_overlap_sec"], 0.0)
                elif sc_name == "S3_imbalanced":
                    self.assertGreater(meta["actual_majority_share"], 0.70)

    def test_educational_windowing_and_eigengap(self) -> None:
        windows = build_sliding_windows([(0.0, 5.0)], window_sec=1.5, step_sec=0.5)
        self.assertGreater(len(windows), 5)

        # Two clearly separated orthogonal speaker clusters in embedding space
        e1 = np.array([[1.0, 0.0, 0.0]] * 4)
        e2 = np.array([[0.0, 1.0, 0.0]] * 4)
        embs = np.vstack([e1, e2])
        sim = cosine_similarity_matrix(embs)
        k_est = estimate_num_speakers_eigengap(sim, min_k=1, max_k=5)
        self.assertEqual(k_est, 2)

        segs = windows_to_segments(
            [(0.0, 1.5), (0.5, 2.0), (2.0, 3.5), (2.5, 4.0)],
            labels=[0, 0, 1, 1],
        )
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0].speaker, "SPEAKER_00")
        self.assertEqual(segs[1].speaker, "SPEAKER_01")

    def test_colab_notebook_is_valid_json(self) -> None:
        nb_path = Path("notebooks/phase1_diarization_colab.ipynb")
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        self.assertGreaterEqual(len(data["cells"]), 7)


if __name__ == "__main__":
    unittest.main()
