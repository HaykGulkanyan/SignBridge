# SignBridge Phase 1 — Implementation Plan

Every requirement in `Instructions_prompt.md` mapped to the file(s) that implement it.
Build order follows the spec's Execution instructions; data-pipeline scripts are
delivered first so long-running extraction can start immediately.

User adjustments incorporated:
1. `config/gloss_aliases.yaml` must only map to glosses that actually exist in the
   ASL Citizen split CSVs — never invented names. `filter_vocab.py` validates every
   alias target against the CSV gloss set and lists unmatched vocab words in the
   coverage report (with near-miss suggestions) so aliases are added manually.
2. If the coverage report shows missing glosses, `tools/record_sign.py` is delivered
   immediately after `extract_keypoints.py` so self-recording can run in parallel
   with the rest of the build.

## Repository layout

```
SignBridge/
├── ASL_Citizen/                  # dataset (already present, untouched)
├── config/
│   ├── vocab.yaml                # 196-gloss target vocabulary by category
│   ├── gloss_aliases.yaml        # alias map (validated against real CSV glosses)
│   ├── train.yaml                # all model/training hyperparameters
│   └── inference.yaml            # all realtime thresholds & LLM settings
├── signbridge/                      # the installable package
│   ├── __init__.py
│   ├── config.py                 # YAML loading, config hashing, seeding
│   ├── vocab.py                  # gloss normalization + matching rules
│   ├── keypoints.py              # MediaPipe extraction & normalization core
│   ├── augment.py                # keypoint-space augmentations
│   ├── data.py                   # Dataset, resampling, samplers, loaders
│   ├── model.py                  # Transformer encoder + BiLSTM baseline
│   ├── calibrate.py              # temperature scaling + ECE
│   ├── events.py                 # GlossEvent / UtteranceEvent dataclasses
│   ├── realtime.py               # webcam loop, motion gate, emission logic
│   ├── llm.py                    # GPT-4o-mini gloss→sentence correction
│   └── cli.py                    # `signbridge run` CLI entry point
├── scripts/
│   ├── check_gpu.py              # FIRST setup step: CUDA / sm_120 check
│   ├── verify_dataset.py         # first data step: CSV↔file integrity
│   ├── filter_vocab.py           # vocab matching + coverage report
│   ├── extract_keypoints.py      # multiprocessing MediaPipe extraction
│   ├── augment.py                # augmentation preview/self-test CLI
│   ├── evaluate.py               # test-split metrics, confusions, plots
│   ├── export_model.py           # TorchScript + ONNX export
│   ├── benchmark.py              # CPU/GPU latency per window
│   └── cleanup_videos.py         # optional raw-video deletion (off by default)
├── train.py                      # training loop (root-level per spec naming)
├── finetune.py                   # personal-recording fine-tuning
├── eval/
│   └── sentence_accuracy.py      # 40-utterance sentence-level evaluation
├── tools/
│   └── record_sign.py            # webcam self-recording for missing glosses
├── tests/                        # pytest unit tests
├── reports/                      # generated: coverage, skipped clips, confusions
├── data/                         # generated: keypoints-<hash8>/, selected clips
├── runs/                         # generated: timestamped training runs
├── requirements.txt              # pinned deps (torch separate via cu128 index)
├── pyproject.toml                # package metadata + `signbridge` console script
├── tasks.ps1                     # full PowerShell command sequence
├── README.md                     # beginner Windows-11 walkthrough
└── DECISIONS.md                  # every judgment call, recorded
```

## Requirement → file map

| Spec requirement | Implemented in |
|---|---|
| GPU/CUDA verification first, sm_120 troubleshooting | `scripts/check_gpu.py`, README troubleshooting |
| Python 3.12 venv via `py -3.12`, mediapipe install check | README setup, `tasks.ps1` |
| Pinned requirements, two-step torch cu128 install | `requirements.txt`, README |
| 196-gloss target vocab by category, deduped | `config/vocab.yaml` (validated by `signbridge/vocab.py`) |
| Target vs training vocabulary distinction; output layer = training vocab only | `scripts/filter_vocab.py` → `data/vocab_resolved.json`; `signbridge/data.py`, `signbridge/model.py` |
| Dataset verification (missing/extra files, per-split counts, fail loudly) | `scripts/verify_dataset.py` |
| Gloss matching: numeric variants, compounds, hyphen/apostrophe normalization, alias map (CSV-validated), labels only from CSV Gloss column, tolerant NA parsing | `signbridge/vocab.py`, `scripts/filter_vocab.py`, `config/gloss_aliases.yaml` |
| Coverage report + `reports/missing_glosses.md` (no pipeline failure); unmatched words listed with near-miss suggestions for manual aliasing | `scripts/filter_vocab.py` |
| Keypoint extraction: 2×21 hands + pose subset, shoulder/torso normalization, zero-masked hands, per-clip .npy + manifest, progress+ETA, resumable, multiprocessing (Windows-safe) | `signbridge/keypoints.py`, `scripts/extract_keypoints.py` |
| Quality gate (<40% hand frames or <8 valid frames) + `reports/skipped_clips.csv` | `signbridge/keypoints.py`, `scripts/extract_keypoints.py` |
| Config-hashed output dir `data/keypoints-<hash8>/`, refuse mismatched re-runs | `signbridge/config.py`, `scripts/extract_keypoints.py` |
| Optional raw-video cleanup, warned, off by default | `scripts/cleanup_videos.py` |
| Augmentations: temporal crop/stretch, rotation/scale/translation, flip w/ hand swap, landmark dropout, on-the-fly in DataLoader | `signbridge/augment.py`, wired in `signbridge/data.py`; preview via `scripts/augment.py` |
| Transformer encoder (fixed-length resample, seq_len 32/48/64 from config, learned pos-enc, CLS pooling, ≤8M params) + BiLSTM baseline behind config flag | `signbridge/model.py`, `config/train.yaml` |
| Official signer-disjoint splits, persisted resolved file lists | `scripts/filter_vocab.py`, `train.py` run snapshot |
| CE + label smoothing, AdamW, cosine warmup, AMP, early stopping, best checkpoint, resume | `train.py` |
| Class-balanced sampling if min-class < 40% of median; log weights | `signbridge/data.py`, `train.py` |
| OOM → auto-halve batch + warn; 8 GB VRAM / 16 GB RAM sizing; `__main__` guards; safe num_workers | `train.py`, `signbridge/data.py` |
| Temperature scaling + ECE before/after; calibrated confidences downstream | `signbridge/calibrate.py`, `train.py`, `signbridge/realtime.py` |
| TensorBoard scalars (loss, top-1, top-3, LR) | `train.py`, README command |
| Timestamped `runs/` dirs, never overwrite; reproducibility snapshot (config, pip freeze, torch/CUDA, GPU, manifest hash) | `train.py` |
| Epoch-time estimate + total ETA after first epoch | `train.py` |
| Test eval: top-1/3/5 overall & per-class, confusion PNG, JSON metrics, `reports/confusions.json` (30 pairs), `reports/worst_classes.json` | `scripts/evaluate.py` |
| TorchScript + ONNX export incl. temperature; CPU/GPU latency benchmark | `scripts/export_model.py`, `scripts/benchmark.py` |
| Realtime: rolling buffer, stride, calibrated confidence threshold ×K windows, motion-energy hysteresis gate (start/stop thresholds, N_idle, no-hands = zero energy), repeat suppression, top-3 on every emission, 1.2 s utterance segmentation | `signbridge/realtime.py`, `config/inference.yaml` |
| GlossEvent / UtteranceEvent structured events | `signbridge/events.py` |
| CLI `signbridge run`, `--speak` (pyttsx3), `--no-llm`; DirectShow fallback + camera error messages | `signbridge/cli.py`, `signbridge/realtime.py` |
| LLM module: gpt-4o-mini, top-3 + confidences, 6-sentence context, confusable pairs, strict JSON w/ resolved_glosses, 5 few-shot examples, defensive parse + retry + fallback, backoff, JSONL logging | `signbridge/llm.py` |
| Sentence-level eval: 40 scripted utterances from test-split videos, exact-gloss-recovery + GPT-judged semantic match, ≥90% target | `eval/sentence_accuracy.py` |
| Miss-target reporting with gap + concrete recommendations | `scripts/evaluate.py`, `eval/sentence_accuracy.py` |
| Self-recording + fine-tuning (sample weighting, head-only option) | `tools/record_sign.py`, `finetune.py` |
| Unit tests: normalization, flip correctness, emission window, gate hysteresis, segmentation, quality gate, gloss matching, LLM prompt/JSON/fallback | `tests/test_*.py` |
| Beginner README (PowerShell, runtimes, troubleshooting) + `tasks.ps1` | `README.md`, `tasks.ps1` |
| Deterministic seeds | `signbridge/config.py` (`set_seed`), used by all entry points |

## Build order

1. Skeleton + configs + requirements + `check_gpu.py`
2. `verify_dataset.py` → `filter_vocab.py` → `extract_keypoints.py` (user starts these immediately)
   - `tools/record_sign.py` follows immediately if coverage shows missing glosses
3. Model + training (`signbridge/model.py`, `signbridge/data.py`, `train.py`)
4. Calibration + evaluation + export (`calibrate.py`, `evaluate.py`, `export_model.py`, `benchmark.py`)
5. Realtime module (`events.py`, `realtime.py`, `cli.py`)
6. LLM module (`llm.py`)
7. Sentence-level evaluation (`eval/sentence_accuracy.py`)
8. Tests + README + `tasks.ps1` (+ `finetune.py`)
