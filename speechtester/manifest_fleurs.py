"""Deterministic FLEURS test-split manifest builder (non-English WER sets).

Mirrors manifest.py: every N-th utterance of the id-sorted test split, audio
extracted to 16 kHz mono WAV, FLEURS' normalized `transcription` taken verbatim
as `ref`. Reads the HF `google/fleurs` parquet for one language config
(e.g. fr_fr, de_de, ru_ru), so only the test split (~0.4-0.7 GB) is downloaded.
FLEURS is the per-language set the HF Open ASR Leaderboard reports, so published
numbers can be compared directly against measured ones.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path


def build_manifest(lang_config: str, out_dir: Path, stride: int, cache_dir: str | None) -> list[dict]:
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    parquet = hf_hub_download(
        "google/fleurs", f"parquet-data/{lang_config}/test-00000-of-00001.parquet",
        repo_type="dataset", local_dir=cache_dir,
    )
    t = pq.read_table(parquet, columns=["id", "audio", "transcription"])
    ids, audio, refs = (t.column(c).to_pylist() for c in ("id", "audio", "transcription"))

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i in sorted(range(len(ids)), key=lambda k: ids[k])[::stride]:
        wav, sr = sf.read(io.BytesIO(audio[i]["bytes"]), dtype="float32")
        if sr != 16000 or wav.ndim != 1:
            raise ValueError(f"{ids[i]}: expected 16 kHz mono, got {sr} Hz shape {wav.shape}")
        path = out_dir / f"{ids[i]}.wav"
        sf.write(path, wav, sr, subtype="PCM_16")
        # store the path relative to the repo (like manifest.py), never absolute
        manifest.append({"utt": str(ids[i]), "path": path.as_posix(), "ref": refs[i]})
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lang", required=True, help="FLEURS config, e.g. fr_fr | de_de | ru_ru")
    ap.add_argument("--out-dir", required=True, help="where WAVs are written (keep out of git)")
    ap.add_argument("--stride", type=int, default=4, help="keep every N-th utterance (default 4 ≈ 170-215 utts)")
    ap.add_argument("--out", required=True, help="output manifest JSON path")
    ap.add_argument("--cache-dir", default=None, help="HF download cache dir (default: ~/.cache/huggingface)")
    a = ap.parse_args()

    man = build_manifest(a.lang, Path(a.out_dir), a.stride, a.cache_dir)
    words = sum(len(m["ref"].split()) for m in man)
    Path(a.out).write_text(json.dumps(man, indent=0, ensure_ascii=False))
    print(f"{a.lang}: {len(man)} utterances, {words} reference words -> {a.out}")


if __name__ == "__main__":
    main()
