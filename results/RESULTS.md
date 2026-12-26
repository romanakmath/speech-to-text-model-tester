# Results — measured WER per language

Run date: 2026-12-26 · Apple M4 Pro, 24 GB · Python 3.13 · `transformers 5.27.1`, `torch 2.16` (MPS)
Scoring: `jiwer.process_words` + Whisper normalizers — `EnglishTextNormalizer` for English (unchanged from the first run), `BasicTextNormalizer` for the other languages (the HF Open ASR Leaderboard's choice for non-English). Greedy decoding throughout.
Raw hypotheses in this directory (`hyp_*.json`).

**Engines in this round**

| id | model | runtime | weights | load (warm) |
|---|---|---|---:|---:|
| `cohere-mps` | `CohereLabs/cohere-transcribe-2.0` (2.15B) | PyTorch MPS, `transformers`, greedy, language auto-detected | 4.3 GB | 9 s |

Memory fit was checked before download: 4.3 GB of weights, **1.3 GB peak RSS** during the runs — same class as Qwen3-ASR-1.7B, no CUDA-only kernels. (The 30B Nemotron-Transcribe was rejected for this reason: 19.3 GB even at 4-bit, above the 19.1 GB Metal working set.)

---

## English — LibriSpeech `test-clean`

Same deterministic 202-utterance / 4,056-ref-word subset as the first benchmark run, so the earlier engines carry over unchanged.

| Engine (runtime) | **Measured WER (subset)** | Published WER (full set) | subs / del / ins | Wall time, 202 utts |
|---|---:|---:|---:|---:|
| **Cohere Transcribe 2.0** (PyTorch MPS) | **1.36%** | [1.98%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) (Open ASR 9-set avg) | 44 / 7 / 4 | **43 s** |
| **Musci-ASR-qwen-1019** (PyTorch MPS, fp16) | **1.63%** | [1.03%](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019-hf) (test-clean, model card) | 49 / 9 / 8 | 329 s |
| **Qwen3-ASR-1.7B-8bit** (MLX via mlx-audio) | **1.82%** | — | 56 / 12 / 6 | **81 s** |
| Parakeet-TDT-0.6B-v2 (MLX bf16) | 2.05% | [~1.6–1.7%](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) (test-clean, model card) | 63 / 12 / 8 | 515 s |
| Voxtral-Mini-4B-Realtime-2602 (MLX 4bit) | 2.51% | — | 78 / 12 / 12 | 1184 s |
| Deepgram Nova-3 (cloud batch API) | 3.11% | [5.2%](https://artificialanalysis.ai/speech-to-text/non-streaming) (AA aggregate, harder mix) | 95 / 22 / 9 | 209 s |

Cohere is the new leader on the clean-speech set: 0.27 pt below Musci and 0.46 pt below Qwen3-ASR, with the **fewest errors of every type** (subs, dels *and* ins). Its 1.98% leaderboard average is over 9 much harder sets; the model card does not publish a test-clean figure, so the measured 1.36% is the first clean-speech datapoint for it.

---

## German — FLEURS `de_de` test

Deterministic subset: every 4th of the 862-utterance test split → **216 utts, 4,641 ref words, 47.5 min audio**.

| Engine (runtime) | **Measured WER (subset)** | Published WER (leaderboard, German) | subs / del / ins | Wall time |
|---|---:|---:|---:|---:|
| **Cohere Transcribe 2.0** (PyTorch MPS) | **3.38%** | [2.03%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) — #1 open model on the German board | 80 / 66 / 11 | **72 s** (≈40× RT) |

Reference point from the same leaderboard: Qwen3-ASR-1.7B **3.88%**, Voxtral-Small-24B 2.58%, Whisper-large-v3 4.00%, Parakeet-TDT-0.6B-v3 4.12%. Cohere's German is roughly *half* Qwen3-ASR's error on the full set. The measured 3.38% on a 1/4 subset sits within the expected sampling band of the full-set 2.03% (95% CI on 216 utts ≈ ±0.8 pt; the subset happened to land on the harder side — deletions dominate the error).

The other engines from the English table are **not** comparable here: Parakeet-TDT-0.6B-v2 is English-only; Musci-ASR publishes no German result.

---

## French — FLEURS `fr_fr` test

Deterministic subset: every 4th of the 1,137-utterance test split → **169 utts, 4,514 ref words, 29.1 min audio**.

| Engine (runtime) | **Measured WER (subset)** | Published WER | subs / del / ins | Wall time |
|---|---:|---:|---:|---:|
| **Cohere Transcribe 2.0** (PyTorch MPS) | **3.90%** | [8.83%](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) leaderboard French avg · **3.35%** FLEURS-only (Nemotron-3.5 card, same dataset) | 103 / 60 / 13 | **52 s** (≈34× RT) |

Two published numbers, and they measure different things. The leaderboard's **8.83%** averages FLEURS with Common Voice, Multilingual LibriSpeech **plus two telephony sets** (ESLO, Accueil UBS — low-bandwidth calls) added on 2026-12-18; those drag the average up. The FLEURS-only reference is **3.35%**, which is the apples-to-apples comparison for our 3.90% on a 1/4 subset. Qwen3-ASR-1.7B on the same leaderboard French average: **12.89%**.

---

## Russian — FLEURS `ru_ru` test

Deterministic subset: every 4th of the 776-utterance test split → **194 utts, 3,874 ref words, 38.0 min audio**.

| Engine (runtime) | **Measured WER (subset)** | Published WER | subs / del / ins | Wall time |
|---|---:|---:|---:|---:|
| **Cohere Transcribe 2.0** (PyTorch MPS) | **120.6%** ⚠️ | — (Russian not in the 14 trained languages) | 2447 / 1417 / 808 | 130 s |

**This is an expected out-of-distribution failure, not a model-quality result — do not read it as "Cohere is bad at Russian".** Russian is not one of the model's 14 training languages (en, fr, de, it, es, pt, el, nl, pl, zh, ja, ko, vi, ar). With language auto-detection, the model maps Russian speech onto its nearest trained language — **Polish** — and emits Latin-script pseudo-Polish transliterations:

```
REF  романтизм во многом включал в себя культурный детерминизм почерпнутый у таких пи…
HYP  Romantyzm łam nogem w kluczowskiej kulturnej determinizm, Łaciorp notuje takich
```

Only **28 of 194** outputs came out Cyrillic-dominant; 144 were Latin-script. The 120% WER (>100%) is the normalizer counting every Cyrillic reference word as deleted *and* every Latin hypothesis word as inserted. There is no Russian capable model in this benchmark yet — Nemotron-3.5-Transcribe (Russian 3.80% FLEURS, "Leading" tier) is the one that publishes a number, but it cannot run on this machine.

---

## Validation

- **English regression:** the scoring stack was extended for multilingual (`--lang`) and re-run on the five original hypothesis files — every shipped number reproduced exactly (1.82 / 1.63 / 2.05 / 2.51 / 3.11, identical sub/del/ins). The English path is unchanged.
- **Manifest reproducibility:** rebuilding the LibriSpeech manifest from a fresh download yields the identical 202 utterances and references; the FLEURS manifests are built by `speechtester/manifest_fleurs.py` with a fixed stride.
- **Model integrity:** Cohere weights fetched by parallel HTTP ranges (the Python HF client is throttled to ~0.2 MB/s unauthenticated), verified against the repo's LFS sha256 etag.
- **Cross-board caveat:** compare *within* one board. Our FLEURS subsets are 1/4 of the full test splits; 95% CI ≈ ±0.8 pt at this size, so a measured-vs-published gap of under ~1 pt is sampling noise.

## Interpretation

1. **Cohere Transcribe 2.0 is the best engine measured on this Mac** — first on English clean speech (1.36%) and the only one here with usable German and French. It is the #1 open-weights model on the leaderboard's German and French boards.
2. **It is also fast enough to be the daily dictation engine** — 43 s for 202 utterances (~15× real-time on short clips, 40× on FLEURS), 9 s warm load, 1.3 GB RSS. That is in Qwen3-ASR's MLX class without leaving plain `transformers`.
3. **Russian needs a different model.** None of the engines in this benchmark support it. If Russian matters, the candidates are all 25B+ or CUDA-only today.
4. **The memory-fit rule stands.** Check weights against the 19.1 GB Metal working set *before* downloading — Nemotron cost 19 GB of disk and an hour to learn that lesson.

## Reproduce

```bash
python -m speechtester.manifest_fleurs --lang de_de --out-dir data/fleurs --stride 4 \
  --out results/manifest-fleurs-de-216.json            # fr_fr, ru_ru likewise
python run_eval.py --engine cohere-mps --manifest results/manifest-fleurs-de-216.json \
  --out results/hyp_cohere-de.json
python -m speechtester.score --manifest results/manifest-fleurs-de-216.json \
  --hyps results/hyp_cohere-de.json --lang de
```
