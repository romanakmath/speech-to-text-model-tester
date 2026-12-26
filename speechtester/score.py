"""Corpus-level WER scoring: jiwer + Whisper's official text normalizers.

This is the scoring stack that produced the validated numbers in
results/RESULTS.md. Do NOT replace it with ad-hoc token canonicalization —
that is exactly what made the first round of measurements unreliable.

English uses `EnglishTextNormalizer` (unchanged, so the shipped numbers stay
reproducible). Other languages use Whisper's `BasicTextNormalizer` — the same
choice the HF Open ASR Leaderboard makes for its non-English sets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from jiwer import process_words
from transformers.models.whisper.english_normalizer import (
    BasicTextNormalizer,
    EnglishTextNormalizer,
)

NORMALIZERS = {"en": EnglishTextNormalizer, "fr": BasicTextNormalizer, "de": BasicTextNormalizer, "ru": BasicTextNormalizer}


def normalizer(lang: str):
    if lang not in NORMALIZERS:
        raise SystemExit(f"unsupported --lang '{lang}'; known: {sorted(NORMALIZERS)}")
    return NORMALIZERS[lang]({})


def score(manifest_path: str, hyp_paths: list[str], lang: str = "en", json_out: str | None = None) -> None:
    N = normalizer(lang)
    manifest = json.loads(Path(manifest_path).read_text())

    header = f"{'engine':36} {'utt-err':>7} {'WER%':>7} {'subs':>6} {'del':>5} {'ins':>5} {'ref-w':>6}"
    print(header)
    print("-" * len(header))

    rows = []
    for hp in hyp_paths:
        hyps = json.loads(Path(hp).read_text())
        refs, hyp_list, errors = [], [], 0
        for m in manifest:
            hyp = hyps.get(m["utt"], "")
            if hyp.startswith("__ERROR__") or hyp == "":
                errors += 1
                hyp = ""
            refs.append(N(m["ref"]))
            hyp_list.append(N(hyp))

        res = process_words(refs, hyp_list)
        n_ref = sum(len(r.split()) for r in refs)
        S, D, I = res.substitutions, res.deletions, res.insertions
        wer_pct = 100 * (S + D + I) / max(n_ref, 1)
        name = Path(hp).stem.replace("hyp_", "")
        print(f"{name:36} {errors:>7} {wer_pct:>6.2f} {S:>6} {D:>5} {I:>5} {n_ref:>6}")
        rows.append({"engine": name, "hyp_file": str(hp), "lang": lang, "manifest": str(manifest_path),
                     "utts": len(manifest), "utt_errors": errors, "ref_words": n_ref,
                     "wer_pct": round(wer_pct, 2), "subs": S, "dels": D, "ins": I})

    if json_out:
        Path(json_out).write_text(json.dumps(rows, indent=2))
        print(f"-> {json_out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--hyps", nargs="+", required=True, help="hyp_*.json files")
    ap.add_argument("--lang", default="en", choices=sorted(NORMALIZERS), help="text normalizer (default: en)")
    ap.add_argument("--json-out", default=None, help="also write per-engine scores as JSON")
    a = ap.parse_args()
    score(a.manifest, a.hyps, a.lang, a.json_out)


if __name__ == "__main__":
    main()
