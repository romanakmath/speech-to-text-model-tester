# Results — measured WER per language

Run dates: 2026-12-26 (`cohere-mps`), 2026-12-27 (`qwen3asr-mlx` DE/FR/RU) · Apple M4 Pro, 24 GB · Python 3.13 · `transformers 5.27.1`, `torch 2.16` (MPS), `mlx-audio 0.6.13`, `mlx 0.33.0`
Scoring: `jiwer.process_words` + Whisper normalizers applied to both references and hypotheses — `EnglishTextNormalizer` for English (unchanged from the first run), `BasicTextNormalizer` for DE/FR/RU (lowercases, strips `[...]`/`<...>`/`(...)`, applies NFKC, turns markers/symbols/punctuation into spaces while keeping precomposed diacritics, and collapses whitespace; the HF Open ASR Leaderboard's choice for non-English). All WERs and `ref-w` denominators use **normalized** word counts; see [Text normalization](../README.md#text-normalization) for details. Greedy decoding throughout.
Raw hypotheses in this directory (`hyp_*.json`).

**Engines in this round**

| id | model | runtime | weights | load (warm) |
|---|---|---|---:|---:|
| `cohere-mps` | `CohereLabs/cohere-transcribe-2.0` (2.15B) | PyTorch MPS, `transformers`, greedy, language auto-detected | 4.3 GB | 9 s |
| `qwen3asr-mlx` | `mlx-community/Qwen3-ASR-1.7B-8bit` | MLX via `mlx-audio`, greedy, language auto-detected | 2.3 GB | 4.4 s |

Memory fit was checked before download: `cohere-mps` uses 4.3 GB of weights and **1.3 GB peak RSS**; `qwen3asr-mlx` uses 2.3 GB on disk and **1.5–2.1 GB peak RSS** (4.7–4.8 GB peak memory footprint), both with no CUDA-only kernels. (The 30B Nemotron-Transcribe was rejected for this reason: 19.3 GB even at 4-bit, above the 19.1 GB Metal working set.)

## Overview — measured WER across 4 languages

| Engine (runtime) | English<br>`test-clean` (202 utts) | German<br>FLEURS `de_de` (216) | French<br>FLEURS `fr_fr` (169) | Russian<br>FLEURS `ru_ru` (194) |
|---|---:|---:|---:|---:|
| **Cohere Transcribe 2.0** (PyTorch MPS) | **1.36%** | **3.38%** | **3.90%** | 120.6% ⚠️ (unsupported) |
| **Qwen3-ASR-1.7B-8bit** (MLX via mlx-audio) | 1.82% | 4.16% | 4.34% | **6.58%** |

---

## English — LibriSpeech `test-clean`

Same deterministic 202-utterance subset (**4,027 raw / 4,056 normalized** reference words) as the first benchmark run, so the earlier engines carry over unchanged.

| Engine (runtime) | **Measured WER (subset)** | Published WER (full set) | subs / del / ins | Wall time, 202 utts |
|---|---:|---:|---:|---:|
| **Cohere Transcribe 2.0** (PyTorch MPS) | **1.36%** | [1.98%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) (Open ASR 9-set avg) | 44 / 7 / 4 | **43 s** |
| **Musci-ASR-qwen-1019** (PyTorch MPS, fp16) | **1.63%** | [1.03%](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019-hf) (test-clean, model card) | 49 / 9 / 8 | 329 s |
| **Qwen3-ASR-1.7B-8bit** (MLX via mlx-audio) | **1.82%** | [1.63%](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (test-clean, model card) | 56 / 12 / 6 | **81 s** |
| Parakeet-TDT-0.6B-v2 (MLX bf16) | 2.05% | [~1.6–1.7%](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) (test-clean, model card) | 63 / 12 / 8 | 515 s |
| Voxtral-Mini-4B-Realtime-2602 (MLX 4bit) | 2.51% | — | 78 / 12 / 12 | 1184 s |
| Deepgram Nova-3 (cloud batch API) | 3.11% | [5.2%](https://artificialanalysis.ai/speech-to-text/non-streaming) (AA aggregate, harder mix) | 95 / 22 / 9 | 209 s |

Cohere is the new leader on the clean-speech set: 0.27 pt below Musci and 0.46 pt below Qwen3-ASR, with the **fewest errors of every type** (subs, dels *and* ins). Its 1.98% leaderboard average is over 9 much harder sets; the model card does not publish a test-clean figure, so the measured 1.36% is the first clean-speech datapoint for it.

---

## German — FLEURS `de_de` test

Deterministic subset: every 4th of the 862-utterance test split → **216 utts, 4,587 raw / 4,641 normalized ref words, 47.5 min audio**.

| Engine (runtime) | **Measured WER (subset)** | Published WER (leaderboard, German) | subs / del / ins | Wall time |
|---|---:|---:|---:|---:|
| **Cohere Transcribe 2.0** (PyTorch MPS) | **3.38%** | [2.03%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) — #1 open model on the German board | 80 / 66 / 11 | **72 s** (≈40× RT) |
| **Qwen3-ASR-1.7B-8bit** (MLX via mlx-audio) | **4.16%** | [3.88%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) (German board) | 145 / 31 / 17 | 132 s (≈22× RT) |

Cohere leads Qwen3-ASR-1.7B-8bit by **0.78 pt** on this subset (3.38% vs 4.16%), driven by fewer substitutions (80 vs 145) despite more deletions (66 vs 31). Reference points from the same leaderboard: Voxtral-Small-24B 2.58%, Whisper-large-v3 4.00%, Parakeet-TDT-0.6B-v3 4.12%. Qwen3-ASR's measured 4.16% (8-bit MLX) lands within 0.28 pt of its full-board 3.88%; Cohere's 3.38% on a 1/4 subset sits on the harder side of its full-set 2.03% (95% CI on 216 utts ≈ ±0.8 pt).

The other engines from the English table are **not** comparable here: Parakeet-TDT-0.6B-v2 is English-only; Musci-ASR publishes no German result.

---

## French — FLEURS `fr_fr` test

Deterministic subset: every 4th of the 1,137-utterance test split → **169 utts, 4,297 raw / 4,514 normalized ref words, 29.1 min audio**.

| Engine (runtime) | **Measured WER (subset)** | Published WER | subs / del / ins | Wall time |
|---|---:|---:|---:|---:|
| **Cohere Transcribe 2.0** (PyTorch MPS) | **3.90%** | [8.83%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) leaderboard French avg · **3.35%** FLEURS-only (Nemotron-3.5 card, same dataset) | 103 / 60 / 13 | **52 s** (≈34× RT) |
| **Qwen3-ASR-1.7B-8bit** (MLX via mlx-audio) | **4.34%** | [12.89%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) leaderboard French avg | 149 / 37 / 10 | 100 s (≈17× RT) |

Two published numbers, and they measure different things. The leaderboard's **8.83%** (Cohere) and **12.89%** (Qwen3-ASR-1.7B) average FLEURS with Common Voice, Multilingual LibriSpeech **plus two telephony sets** (ESLO, Accueil UBS — low-bandwidth calls) added on 2026-12-18; those drag the averages up. On clean read FLEURS `fr_fr` alone, Qwen3-ASR-1.7B-8bit scores **4.34%** — only **0.44 pt** behind Cohere's **3.90%** (and well inside the ±0.8 pt subset CI). The FLEURS-only reference for Cohere is **3.35%**, which is the apples-to-apples comparison for our 3.90% on a 1/4 subset.

---

## Russian — FLEURS `ru_ru` test

Deterministic subset: every 4th of the 776-utterance test split → **194 utts, 3,841 raw / 3,874 normalized ref words, 38.0 min audio**.

| Engine (runtime) | **Measured WER (subset)** | Published WER | subs / del / ins | Wall time |
|---|---:|---:|---:|---:|
| **Qwen3-ASR-1.7B-8bit** (MLX via mlx-audio) | **6.58%** | — (no Russian board on HF Open ASR; [4.90%](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) 12-lang FLEURS avg) | 202 / 43 / 10 | 132 s (≈17× RT) |
| **Cohere Transcribe 2.0** (PyTorch MPS) | **120.6%** ⚠️ | — (Russian not in the 14 trained languages) | 2447 / 1417 / 808 | 130 s |

**Qwen3-ASR-1.7B-8bit is the only engine benchmarked here that supports Russian**, outputting **194 of 194** Cyrillic-dominant transcripts (0 Latin, 0 empty, 0 errors).

**Cohere's 120.6% is an expected out-of-distribution failure, not a model-quality result — do not read it as "Cohere is bad at Russian".** Russian is not one of the model's 14 training languages (en, fr, de, it, es, pt, el, nl, pl, zh, ja, ko, vi, ar). With language auto-detection, the model maps Russian speech onto its nearest trained language — **Polish** — and emits Latin-script pseudo-Polish transliterations:

```
REF  романтизм во многом включал в себя культурный детерминизм почерпнутый у таких пи…
HYP  Romantyzm łam nogem w kluczowskiej kulturnej determinizm, Łaciorp notuje takich
```

Only **28 of 194** Cohere outputs came out Cyrillic-dominant; 144 were Latin-script and 21 were empty. The 120% WER (>100%) is the normalizer counting every Cyrillic reference word as deleted *and* every Latin hypothesis word as inserted. For reference, Nemotron-3.5-Transcribe publishes 3.80% on Russian FLEURS ("Leading" tier), but it cannot run on this machine.

---

## Validation

- **English regression:** the scoring stack was extended for multilingual (`--lang`) and re-run on the five original hypothesis files — every shipped number reproduced exactly (1.82 / 1.63 / 2.05 / 2.51 / 3.11, identical sub/del/ins). The English path is unchanged.
- **Manifest reproducibility:** rebuilding the LibriSpeech manifest from a fresh download yields the identical 202 utterances and references; the FLEURS manifests are built by `speechtester/manifest_fleurs.py` with a fixed stride.
- **Model integrity:** Cohere weights fetched by parallel HTTP ranges (the Python HF client is throttled to ~0.2 MB/s unauthenticated), verified against the repo's LFS sha256 etag.
- **Qwen3-ASR-1.7B-8bit multilingual runs:** completed 216/216 (DE), 169/169 (FR), and 194/194 (RU) with 0 errors and 0 empty outputs; all 194 Russian transcripts are Cyrillic-dominant, and smoke checks confirmed correct auto-detected language labels (`German`, `French`, `Russian`).
- **Cross-board caveat:** compare *within* one board. Our FLEURS subsets are 1/4 of the full test splits; 95% CI ≈ ±0.8 pt at this size, so a measured-vs-published gap of under ~1 pt is sampling noise.

## Interpretation

1. **Cohere Transcribe 2.0 leads on EN / DE / FR** (1.36% / 3.38% / 3.90%) and is the #1 open-weights model on the leaderboard's German and French boards, though on clean FLEURS read speech Qwen3-ASR-1.7B-8bit is within 0.44 pt on French and 0.78 pt on German.
2. **Cohere is also fast enough to be the daily dictation engine** — 43 s for 202 utterances (~15× real-time on short clips, 40× on FLEURS), 9 s warm load, 1.3 GB RSS. Qwen3-ASR-1.7B-8bit runs at 17–22× RT on FLEURS with a 4.4 s warm load and 2.3 GB on disk.
3. **Use Qwen3-ASR-1.7B-8bit when Russian matters.** It is the only engine here covering all four languages locally (en 1.82%, de 4.16%, fr 4.34%, ru 6.58%), avoiding Cohere's pseudo-Polish transliteration on Russian without needing a 25B+ or CUDA-only model.
4. **The memory-fit rule stands.** Check weights against the 19.1 GB Metal working set *before* downloading — Nemotron cost 19 GB of disk and an hour to learn that lesson.

## Reproduce

```bash
python -m speechtester.manifest_fleurs --lang de_de --out-dir data/fleurs --stride 4 \
  --out results/manifest-fleurs-de-216.json            # fr_fr, ru_ru likewise
python run_eval.py --engine cohere-mps --manifest results/manifest-fleurs-de-216.json \
  --out results/hyp_cohere-de.json
python run_eval.py --engine qwen3asr-mlx --manifest results/manifest-fleurs-de-216.json \
  --out results/hyp_qwen-de.json --data-root "$PWD"
python -m speechtester.score --manifest results/manifest-fleurs-de-216.json \
  --hyps results/hyp_cohere-de.json results/hyp_qwen-de.json --lang de
```
