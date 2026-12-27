# speech-to-text-model-tester

Local, reproducible WER benchmarking of speech-to-text (ASR) "ears" on Apple
Silicon (M-series, MLX / MPS), built after a first round of measurements that
turned out to be unreliable — see [docs/PITFALLS.md](docs/PITFALLS.md) for
exactly what went wrong and how this harness avoids it.

## Headline result

LibriSpeech `test-clean`, deterministic subset of **202 utterances / 4,027 raw
reference words (4,056 normalized)** (every 13th of the sorted 2,620), greedy
decoding, scored with `jiwer` + Whisper's official `EnglishTextNormalizer` — WER
uses normalized text (see [Text normalization](#text-normalization)).

| Engine (runtime) | **Measured WER (subset)** | Published WER (full set) | Wall time, 202 utts |
|---|---:|---:|---:|
| **Cohere Transcribe 2.0** (PyTorch MPS) | **1.36%** | [1.98%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) (Open ASR 9-set avg) | **43 s** |
| **Musci-ASR-qwen-1019** (PyTorch MPS, fp16) | **1.63%** | [1.03%](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019-hf) (test-clean, model card) | 329 s |
| **Qwen3-ASR-1.7B-8bit** (MLX via mlx-audio) | **1.82%** | [1.63%](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (test-clean, model card) | **81 s** |
| Parakeet-TDT-0.6B-v2 (MLX bf16) | 2.05% | [~1.6–1.7%](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) (test-clean, model card) | 515 s |
| Voxtral-Mini-4B-Realtime-2602 (MLX 4bit) | 2.51% | — | 1184 s |
| Deepgram Nova-3 (cloud batch) | 3.11% | [5.2%](https://artificialanalysis.ai/speech-to-text/non-streaming) (AA aggregate, harder mix) | 209 s |

**Cohere Transcribe 2.0 leads on EN / DE / FR**, with the fewest subs, dels and ins of any engine on English — **but it does not support Russian** (120.6% OOD failure). **Qwen3-ASR-1.7B-8bit covers all four languages locally** (2.3 GB on disk, 194/194 Cyrillic on Russian) and trails Cohere by 0.44–0.78 pt on EN / DE / FR.

### Multilingual measured WER (4 languages)

Same deterministic subsets on Apple M4 Pro (24 GB); English scored with `EnglishTextNormalizer`, DE / FR / RU with `BasicTextNormalizer`. Full per-language tables (subs/del/ins, wall time, published references) in [results/RESULTS.md](results/RESULTS.md):

| Engine (runtime) | English<br>`test-clean` (202 utts) | German<br>FLEURS `de_de` (216) | French<br>FLEURS `fr_fr` (169) | Russian<br>FLEURS `ru_ru` (194) |
|---|---:|---:|---:|---:|
| **Cohere Transcribe 2.0** (PyTorch MPS) | **1.36%** | **3.38%** | **3.90%** | 120.6% ⚠️ (unsupported) |
| **Qwen3-ASR-1.7B-8bit** (MLX via mlx-audio) | 1.82% | 4.16% | 4.34% | **6.58%** |
| *Published — Cohere (see `RESULTS.md`)* | *[1.98%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) (9-set avg)* | *[2.03%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard)* | *3.35% (FLEURS) / [8.83%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) (avg)* | *—* |
| *Published — Qwen3-ASR-1.7B (see `RESULTS.md`)* | *[1.63%](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (test-clean) / [2.57%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) (9-set avg)* | *[3.88%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard)* | *[12.89%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) (avg)* | *— ([4.90%](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) 12-lang FLEURS avg)* |

**Methodology validation:** Cohere, Musci and Parakeet land within ~0.5–1 pt of their
published scores — the expected subset-sampling offset. The pipeline measures
the same thing the leaderboards measure.

Why the *measured vs published* columns differ:

- 202/2620 utterances → 95% CI ≈ ±0.5 pt (subset noise).
- Scoring normalizer here is Whisper's `EnglishTextNormalizer`; the
  [HF Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard)
  uses its own (slightly different) normalizer.
- Quantized MLX builds (8bit/4bit) can give up a little accuracy vs the bf16
  checkpoints the papers report.

Harder audio (noise, accents, spontaneous speech) is **not** covered by
`test-clean` — leaderboard averages like [Musci's 4.36%](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019-hf) come from 9 tougher
datasets (Earnings-22, URGENT24, …). Use `--dataset test-other` for a
tie-breaker under adverse conditions.

## Text normalization

WER is always computed on **normalized** text — `speechtester/score.py` runs
the same Whisper normalizer on both reference transcripts and model hypotheses
so formatting differences (case, punctuation, filler words, spoken vs digit
numbers) do not count as transcription errors. Every reported WER and `ref-w`
denominator uses the **normalized** word count, not the raw manifest count
printed by `manifest.py` / `manifest_fleurs.py`:

| Language | Manifest (utts) | Raw words | Normalized words (`ref-w`) | Diff |
|---|---|---:|---:|---:|
| EN | `test-clean` (202) | 4,027 | **4,056** | +29 |
| DE | FLEURS `de_de` (216) | 4,587 | **4,641** | +54 |
| FR | FLEURS `fr_fr` (169) | 4,297 | **4,514** | +217 |
| RU | FLEURS `ru_ru` (194) | 3,841 | **3,874** | +33 |

- **`BasicTextNormalizer` (DE / FR / RU):** lowercases text, removes
  bracketed/parenthesized annotations (`[...]`, `<...>`, `(...)`), applies
  Unicode NFKC normalization, turns combining marks, symbols, and punctuation
  into spaces (splitting e.g. `l'été, déjà!` → `l été déjà`, `10.000` →
  `10 000`, and Unicode fractions like `29¾` → `293 4`), and collapses repeated
  whitespace. Precomposed accents/diacritics are kept because `score.py` passes
  `{}` (falsy for `remove_diacritics`).
- **`EnglishTextNormalizer` (EN):** applies the same casing/bracket cleanup,
  then strips fillers (`uh`, `um`, `hmm`, …), expands contractions and titles
  (`don't` → `do not`, `man's` → `man is`, `Mr.` → `mister`), removes symbols
  and diacritics, and converts spoken numbers to digits (`two thousand` →
  `2000`, `twenty seventh eighteen thirty seven` → `27th 1837`). On the 202
  English utterances, expansions (+37 words) outweigh number contractions
  (−8), turning **4,027 raw** into **4,056 normalized** words. `score.py` passes
  an empty spelling map (`{}`), so US/UK variants (`colour`/`color`) stay
  unchanged.

## External leaderboards

The published numbers above cross-check against two public boards. They use
different test sets and normalizers — compare models *within* one board,
never across (Parakeet-TDT-0.6B-v2 reads 6.05% on HF, 6.4% on AA):

- [HF Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) —
  macro-averaged English WER over standard test sets, per-dataset WERs and
  RTFx speed. Open-weights models carry a 🤗 badge; sorting the license
  column sinks the API-only rows.
- [Artificial Analysis Speech-to-Text](https://artificialanalysis.ai/speech-to-text) —
  WER + speed + $/hr for hosted APIs, with separate non-streaming and
  streaming tables; scoring is documented in their
  [methodology](https://artificialanalysis.ai/methodology/speech-to-text). The Nova-3
  "5.2%" cited above is AA's aggregate.

Not covered here: TTS leaderboards ([AA Speech Arena](https://artificialanalysis.ai/text-to-speech),
[HF Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard)) —
those rank mouths, not ears; this harness measures ears only.

## What's in the box

```
run_eval.py            CLI: transcribe a manifest with one engine
speechtester/
  manifest.py          build deterministic LibriSpeech subset + refs
  manifest_fleurs.py   build deterministic FLEURS per-language subset (de/fr/ru/…)
  engines.py           engine registry (load / transcribe)
  eval_librispeech.py  per-engine evaluation loop
  score.py             jiwer + Whisper normalizers, corpus WER (--lang en|fr|de|ru)
bin/make_samples.sh    synthetic numbers/code dictation samples (say → afconvert)
bin/deploy.sh          deploy pi-agent/ files to their live locations
pi-agent/              deployed dictation stack (source of truth):
  dictate-server.py      local ASR server on :31046 (LaunchAgent; standby keeps it warm)
  dictate-menubar.py     global ⌘⇧D hotkey (menu-bar app)
  dictate-webview.ts     pi extension: Meta+D → local/deepgram
  com.roman.dictate-server.plist, com.roman.dictate-menubar.plist
  (the browser overlay pi-web-dictate.js lives in pi-web-improvement/)
results/               raw hypotheses + manifest from the 202-utt run
docs/PITFALLS.md       why the first benchmark lied, and the fixes
```

## Deployment

The files in `pi-agent/` are the **source of truth** for the live dictation
stack (server, menubar hotkey, pi extension, LaunchAgents). Edit them here,
then:

```bash
./bin/deploy.sh
```

They are deployed to `~/.pi/agent/bin/`, `~/.pi/agent/extensions/` and
`~/Library/LaunchAgents/` — see `bin/deploy.sh` for the exact map. The pi-web
browser overlay is not here: it belongs to `pi-web-improvement/`. Always
`git commit && git push` after operational updates.

`dictate-server.py` (bound to `127.0.0.1:31046`) returns
`Access-Control-Allow-Private-Network: true` alongside open CORS headers so
Chromium / VS Code Integrated Browser can still reach local dictation
when `pi-web` is served over HTTPS/HTTP2 (e.g. Tailscale Serve, avoiding
HTTP/1.1's 6-connection per-origin limit).

## Setup (once)

```bash
./setup_venv.sh          # creates .venv with torch, transformers, mlx-audio,
                         # parakeet-mlx, jiwer, librosa, soundfile
                         # + pip install pyarrow (FLEURS manifests)
brew reinstall ffmpeg    # parakeet-mlx shells out to ffmpeg for loading
./bin/make_samples.sh    # optional: synthetic numbers/code samples via macOS `say`
```

## Download + subset LibriSpeech

```bash
curl -L -o /tmp/asr_bench/test-clean.tar.gz \
  https://www.openslr.org/resources/12/test-clean.tar.gz
mkdir -p data && tar xzf /tmp/asr_bench/test-clean.tar.gz -C data

python -m speechtester.manifest \
  --librispeech data/LibriSpeech/test-clean \
  --stride 13 --out results/manifest-librispeech-test-clean-202.json
```

## Evaluate an engine

```bash
python run_eval.py --engine qwen3asr-mlx   --manifest results/manifest-librispeech-test-clean-202.json
python run_eval.py --engine musci-mps      --manifest results/manifest-librispeech-test-clean-202.json
python run_eval.py --engine parakeet-mlx   --manifest results/manifest-librispeech-test-clean-202.json
python run_eval.py --engine cohere-mps     --manifest results/manifest-librispeech-test-clean-202.json --data-root data
python run_eval.py --engine voxtral-mlx    --manifest results/manifest-librispeech-test-clean-202.json
```

Hypotheses land in `hyp_<engine>.json`. Then score (any number of engines):

```bash
python -m speechtester.score \
  --manifest results/manifest-librispeech-test-clean-202.json \
  --hyps results/hyp_qwen.json results/hyp_musci.json

# non-English: pick the normalizer with --lang
python -m speechtester.manifest_fleurs --lang de_de --out-dir data/fleurs --stride 4 \
  --out results/manifest-fleurs-de-216.json
python run_eval.py --engine cohere-mps --manifest results/manifest-fleurs-de-216.json --out results/hyp_cohere-de.json
python -m speechtester.score --manifest results/manifest-fleurs-de-216.json \
  --hyps results/hyp_cohere-de.json --lang de
```

## Engines

| id | weights | runtime | notes |
|---|---|---|---|
| `cohere-mps` | `CohereLabs/cohere-transcribe-2.0` | PyTorch MPS | **best measured WER here** (en 1.36%, de 3.38%, fr 3.90%); 14 languages, #1 open model on the leaderboard's German + French boards; needs `transformers>=5.27.0`; no Russian |
| `qwen3asr-mlx` | `mlx-community/Qwen3-ASR-1.7B-8bit` | MLX | **only engine here covering all 4 languages** (en 1.82%, de 4.16%, fr 4.34%, ru 6.58%); auto-formats numbers; recovers camelCase |
| `musci-mps` | `Musci-research/Musci-ASR-qwen-1019-hf` | PyTorch MPS | published [4.36%](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019-hf) leaderboard-average (GRPO fine-tune of Qwen3-ASR) |
| `parakeet-mlx` | `mlx-community/parakeet-tdt-0.6b-v2` | MLX | NVIDIA TDT, punctuation + caps built in |
| `voxtral-mlx` | `mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit` | MLX | streaming model, batch benchmark here |

Override weights with `--model`. Add an engine by appending a loader/transcriber
pair in `speechtester/engines.py`.

**Check the memory fit before downloading a model.** Weights must sit well
under the Metal working set (`mx.device_info()['max_recommended_working_set_size']`,
19.1 GB on a 24 GB Mac) — a 30B model at 4-bit is still 19 GB and will swap.

## System-wide dictation (any app)

`pi-agent/dictate-menubar.py` runs as a menu-bar app (LaunchAgent
`com.roman.dictate-menubar`). **⌘⇧D anywhere** (FSNotes, Mail, browser…)
toggles recording; on stop the transcript is pasted at the cursor
(clipboard swap + synthetic ⌘V). Engine: **Cohere Transcribe 2.0** (PyTorch
MPS, filler words removed) via `pi-agent/dictate-server.py` on
`127.0.0.1:31046` — Musci-ASR before 2026-12-27; audio stays on the machine.
Visual state cues: floating red **● REC** banner (AppKit,
above all apps/spaces) → orange **⏳ transcribing…** → hidden on paste;
macOS toasts (Python needs notification permission); start/stop beeps;
+12 dB capture gain.

One-time permissions: System Settings → Privacy & Security → (full troubleshooting story: `docs/DICTATION-MENUBAR.md`)
**Accessibility** and **Input Monitoring** → add the venv's *Python*;
**Microphone** prompts on first press.

Deploy with `./bin/deploy.sh`.

## Notes

- Python 3.13, Apple M4 Pro / 24 GB used for the shipped results; anything
  ≥16 GB works, quantized builds preferred.
- All engines decode **batch** (stop-then-transcribe); none stream here.
- Audio never leaves the machine for any of these engines.
