"""Unified end-to-end CLI pipeline for Arabic 2-speaker audio analysis."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from src.asr_align import (
    WordToken,
    assign_words_to_speakers,
    export_dialogue_json,
    export_dialogue_markdown,
    merge_words_into_turns,
    transcribe_faster_whisper,
)
from src.dialogue_analyzer import (
    analyze_dialogue,
    export_analysis_json,
    export_analysis_markdown,
)
from src.edu_diarizer import run_educational_diarization
from src.role_classifier import classify_dialogue_roles
from src.rttm_utils import SpeakerSegment, read_rttm, write_rttm


def _run_pyannote_exclusive(
    wav_path: Path,
    out_rttm_path: Path,
    file_id: str,
    hf_token: Optional[str],
) -> List[SpeakerSegment]:
    import torch
    from pyannote.audio import Pipeline

    token = hf_token or os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN is required when using --diarizer pyannote_excl.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=token)
    pipeline.to(device)
    output = pipeline(str(wav_path))
    segs = [SpeakerSegment(t.start, t.end, spk) for t, spk in output.exclusive_speaker_diarization]
    write_rttm(segs, out_rttm_path, file_id=file_id)
    return segs


def analyze_audio_file(
    audio_path: str | Path,
    output_dir: str | Path,
    diarizer: str = "edu_spectral",
    asr_model: str = "large-v3-turbo",
    language: str = "ar",
    role_mode: str = "multimodal_fused",
    hf_token: Optional[str] = None,
    diarize_fn: Optional[Callable[[Path, Path, str], List[SpeakerSegment]]] = None,
    transcribe_fn: Optional[Callable[[Path], Tuple[str, List[WordToken]]]] = None,
) -> dict:
    """Run full Diarization -> ASR -> Alignment -> Role Classification -> Analysis."""
    wav_path = Path(audio_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    file_id = wav_path.stem

    rttm_path = out_dir / f"{file_id}.rttm"
    if diarize_fn is not None:
        speaker_segs = diarize_fn(wav_path, rttm_path, file_id)
    elif diarizer == "edu_spectral":
        run_educational_diarization(wav_path, rttm_path, file_id=file_id, method="spectral")
        speaker_segs = read_rttm(rttm_path)
    elif diarizer == "pyannote_excl":
        speaker_segs = _run_pyannote_exclusive(wav_path, rttm_path, file_id, hf_token)
    else:
        raise ValueError(f"Unsupported diarizer: {diarizer}")

    if transcribe_fn is not None:
        _, words = transcribe_fn(wav_path)
    else:
        _, words = transcribe_faster_whisper(wav_path, model_size=asr_model, language=language)

    attributed_words = assign_words_to_speakers(words, speaker_segs)
    turns = merge_words_into_turns(attributed_words)
    export_dialogue_json(turns, out_dir / "dialogue.json")
    export_dialogue_markdown(turns, out_dir / "dialogue.md")

    role_map, _ = classify_dialogue_roles(turns, mode=role_mode)
    report = analyze_dialogue(turns, role_map=role_map)
    export_analysis_json(report, out_dir / "analysis_report.json")
    export_analysis_markdown(report, out_dir / "analysis_report.md")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze a 2-speaker Arabic audio file into attributed text and roles."
    )
    parser.add_argument("--audio", required=True, help="Path to 16kHz mono WAV file.")
    parser.add_argument("--output-dir", required=True, help="Directory for output files.")
    parser.add_argument(
        "--diarizer",
        default="edu_spectral",
        choices=["edu_spectral", "pyannote_excl"],
        help="Speaker diarization backend.",
    )
    parser.add_argument("--asr-model", default="large-v3-turbo", help="Faster-Whisper model size.")
    parser.add_argument("--language", default="ar", help="Spoken language code.")
    parser.add_argument(
        "--role-mode",
        default="multimodal_fused",
        choices=["temporal_only", "text_only", "multimodal_fused"],
        help="Role classification feature mode.",
    )
    parser.add_argument("--hf-token", default=None, help="Hugging Face token for pyannote.")
    args = parser.parse_args()

    report = analyze_audio_file(
        audio_path=args.audio,
        output_dir=args.output_dir,
        diarizer=args.diarizer,
        asr_model=args.asr_model,
        language=args.language,
        role_mode=args.role_mode,
        hf_token=args.hf_token,
    )
    print(f"Done. Total turns: {report['total_turns']}. Outputs saved in {args.output_dir}")


if __name__ == "__main__":
    main()
