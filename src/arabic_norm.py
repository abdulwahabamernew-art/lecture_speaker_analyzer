"""Arabic text normalization and WER / CER / cpWER evaluation utilities."""

from __future__ import annotations

import itertools
import re
from typing import Dict, Iterable, List, Sequence

_TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL_RE = re.compile(r"\u0640")
_ALEF_RE = re.compile(r"[أإآٱ]")
_PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06FF]|[\u060C\u061B\u061F\u066A-\u066C\u06D4«»]")
_WHITESPACE_RE = re.compile(r"\s+")

_EASTERN_TO_WESTERN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize_arabic(
    text: str,
    normalize_alef_maksura: bool = True,
    normalize_teh_marbuta: bool = False,
) -> str:
    """Normalize Arabic text for fair ASR evaluation (strip diacritics/punct, unify Alef/digits)."""
    if not text:
        return ""
    out = _TASHKEEL_RE.sub("", text)
    out = _TATWEEL_RE.sub("", out)
    out = _ALEF_RE.sub("ا", out)
    if normalize_alef_maksura:
        out = out.replace("ى", "ي")
    if normalize_teh_marbuta:
        out = out.replace("ة", "ه")
    out = out.translate(_EASTERN_TO_WESTERN_DIGITS)
    out = _PUNCT_RE.sub(" ", out)
    out = _WHITESPACE_RE.sub(" ", out).strip().lower()
    return out


def _levenshtein_distance(ref_seq: Sequence[str], hyp_seq: Sequence[str]) -> int:
    """Compute edit distance between two token/character sequences in O(min(N,M)) space."""
    n, m = len(ref_seq), len(hyp_seq)
    if n == 0:
        return m
    if m == 0:
        return n
    if n < m:
        ref_seq, hyp_seq = hyp_seq, ref_seq
        n, m = m, n

    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        r_tok = ref_seq[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_tok == hyp_seq[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[m]


def compute_wer(reference: str, hypothesis: str, normalize: bool = True) -> float:
    """Compute Word Error Rate (WER) between reference and hypothesis strings."""
    ref_text = normalize_arabic(reference) if normalize else reference.strip()
    hyp_text = normalize_arabic(hypothesis) if normalize else hypothesis.strip()
    ref_words = ref_text.split()
    hyp_words = hyp_text.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein_distance(ref_words, hyp_words) / len(ref_words)


def compute_cer(reference: str, hypothesis: str, normalize: bool = True) -> float:
    """Compute Character Error Rate (CER) ignoring spaces."""
    ref_text = normalize_arabic(reference) if normalize else reference.strip()
    hyp_text = normalize_arabic(hypothesis) if normalize else hypothesis.strip()
    ref_chars = list(ref_text.replace(" ", ""))
    hyp_chars = list(hyp_text.replace(" ", ""))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return _levenshtein_distance(ref_chars, hyp_chars) / len(ref_chars)


def compute_cpwer(
    ref_by_speaker: Dict[str, str],
    hyp_by_speaker: Dict[str, str],
    normalize: bool = True,
) -> float:
    """Compute Concatenated minimum-Permutation Word Error Rate (cpWER).

    Evaluates all speaker-ID permutations between reference and hypothesis speakers
    and returns the minimum total word error rate.
    """
    ref_speakers = list(ref_by_speaker.keys())
    hyp_speakers = list(hyp_by_speaker.keys())

    ref_tokens: Dict[str, List[str]] = {
        spk: (normalize_arabic(txt) if normalize else txt.strip()).split()
        for spk, txt in ref_by_speaker.items()
    }
    hyp_tokens: Dict[str, List[str]] = {
        spk: (normalize_arabic(txt) if normalize else txt.strip()).split()
        for spk, txt in hyp_by_speaker.items()
    }

    total_ref_words = sum(len(toks) for toks in ref_tokens.values())
    if total_ref_words == 0:
        total_hyp_words = sum(len(toks) for toks in hyp_tokens.values())
        return 0.0 if total_hyp_words == 0 else 1.0

    # Pad speaker lists so permutations handle K_hyp != K_ref cleanly
    max_k = max(len(ref_speakers), len(hyp_speakers))
    padded_ref: List[str | None] = list(ref_speakers) + [None] * (max_k - len(ref_speakers))
    padded_hyp: List[str | None] = list(hyp_speakers) + [None] * (max_k - len(hyp_speakers))

    best_edits = float("inf")
    for perm in itertools.permutations(padded_hyp):
        edits = 0
        for r_spk, h_spk in zip(padded_ref, perm):
            r_seq = ref_tokens.get(r_spk, []) if r_spk is not None else []
            h_seq = hyp_tokens.get(h_spk, []) if h_spk is not None else []
            edits += _levenshtein_distance(r_seq, h_seq)
        if edits < best_edits:
            best_edits = edits

    return float(best_edits) / total_ref_words
