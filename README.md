# SignBridge — Phase 1: ASL sign recognition + LLM sentences

SignBridge turns American Sign Language into English text (and optional speech) in
real time. This phase is the core engine: a webcam sign classifier plus a
GPT-4o-mini module that converts recognized gloss sequences into natural
sentences. The TARGET vocabulary is 196 glosses (config\vocab.yaml); the
TRAINING vocabulary — what the default model actually knows — is the 171
glosses covered by ASL Citizen data (plus aliases). Everything runs locally on
Windows 11 except the OpenAI API calls. No web app, no cloud compute.

## Model registry

| Model | Classes | Training corpora | Test top-1 / top-3¹ | Demo mode² | Personalized | Run command |
|---|---|---|---|---|---|---|
| **20260723-1455 (DEFAULT)** | 171 | ASL Citizen | 85.7% / 95.3% | 96.2% | no | `signbridge run` |
| 20260730-2158 | 171 | ASL Citizen + Sem-Lex | **90.8% / 97.0%** | 97.7% | no | `signbridge run --config config\inference_merged171.yaml` |
| 20260730-2226 | 250 | ASL Citizen + Sem-Lex | 89.2% / 96.6%⁴ | 99.3%³ | no | `signbridge run --config config\inference_merged250.yaml` |
| 20260723-1806 | 250 | ASL Citizen | 82.2% / 93.7%⁴ | 98.9%³ | no | `signbridge run --config config\inference_250.yaml` |
| 20260730-2212 (rejected) | 171 | ASL Citizen + Sem-Lex | 90.0% / 96.8% | — | no | capacity experiment, 7.22M params — not adopted |
| 20260730-2252 (rejected) | 171 | ASL Citizen + Sem-Lex | 89.2% / 97.6% | 98.1% | no | Stage-6 multi-task phonological variant — not adopted (lost 1.6 pts top-1) |

¹ Official signer-disjoint ASL Citizen test split, calibrated.
² Demo-vocab masked accuracy on the same test split; each model uses its own
demo vocab (`demo_vocab.yaml` / `demo_vocab_250.yaml`). Not comparable to
full-vocabulary top-1 — the classifier only scores the demo subset.
³ Optimistically biased: demo words were selected using this same test split.
⁴ 250-class rows are evaluated on a larger slice of the same test split
(n=3,482 vs 2,418), so they are not a like-for-like comparison with 171-class
rows.

**Why the default is still the 85.7% model.** Both merged models beat the
baseline on top-1 and demo mode, but Phase-2 gate 5.4 also requires that at
most 10 of the original 171 classes regress by >5 points. The 171-merged model
regresses 15 and the 250-merged 24, so neither was promoted. Cross-corpus
generalization improved substantially (unseen-signer top-1 84.0% → 90.2%); see
DECISIONS.md #30 for the full result and the per-class caveat.

Written for a complete beginner — every command below is PowerShell, run from
the project folder (`c:\Files\SignBridge`).

---

## 1. One-time setup

### 1.0 Install Python 3.12 (if you don't have it)

Your system Python is 3.14, which is too new for MediaPipe. Install **Python
3.12** from <https://www.python.org/downloads/> (check "Add python.exe to PATH"
is NOT required — we use the `py` launcher). Verify:

```powershell
py -3.12 --version    # must print Python 3.12.x
```

### 1.1 Create the environment and install everything

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> If `Activate.ps1` is blocked ("running scripts is disabled"), run once:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and try again.

**PyTorch is a separate, second step.** Your RTX 5060 is a Blackwell GPU
(sm_120); the normal PyPI torch has no kernels for it. Install from the CUDA
12.8 index:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e .          # installs the `signbridge` command
```

Verify MediaPipe installed correctly:

```powershell
python -c "import mediapipe; print('mediapipe OK:', mediapipe.__version__)"
```

### 1.2 FIRST verification step — the GPU check

Run this before anything else:

```powershell
python scripts\check_gpu.py
```

Expected output ends with `All GPU checks passed`. If it fails, see
[Troubleshooting](#troubleshooting).

*(Shortcut: `.\tasks.ps1 setup` does all of section 1.1–1.2 in one go.
`.\tasks.ps1 help` lists every task.)*

### 1.3 OpenAI API key (needed only for LLM sentences)

```powershell
$env:OPENAI_API_KEY = "sk-your-key-here"          # current window only
# or permanently:
[Environment]::SetEnvironmentVariable("OPENAI_API_KEY", "sk-your-key-here", "User")
```

Everything except `signbridge run` (without `--no-llm`) and
`eval\sentence_accuracy.py` works without a key.

### 1.4 Restore trained models and keypoints (fresh clone)

`runs\` (trained models) and `data\keypoints-*\` (extracted keypoints) are
not in git. They are attached to the `artifacts-2026-12-01` GitHub Release.
Restore them from the repo root, and you can skip section 2 entirely:

```powershell
gh release download artifacts-2026-12-01 --dir _restore
tar -xzf _restore\runs.tar.gz
tar -xzf _restore\keypoints-ba2f62e9.tar.gz
tar -xzf _restore\keypoints-semlex-7c947fcd.tar.gz
Remove-Item -Recurse _restore
```

---

## 2. Data pipeline (run in order)

The ASL Citizen dataset must already be extracted at `.\ASL_Citizen`
(`splits\` + `videos\`). It is — don't re-download anything.

### 2.1 Verify the dataset (~1 min)

```powershell
python scripts\verify_dataset.py
```

Confirms every video referenced by the official split CSVs exists. If files
are missing it prints the list and stops — re-extract the archive.

### 2.2 Match the vocabulary (~30 s)

```powershell
python scripts\filter_vocab.py
```

Matches the 196 target glosses (`config\vocab.yaml`) against the dataset and
writes:

- `reports\vocab_coverage.md` — what's covered, with per-split counts, plus
  **suggested aliases** for unmatched words (e.g. GOODBYE ↔ dataset gloss BYE).
  To accept a suggestion, add it to `config\gloss_aliases.yaml` and re-run
  this script. Only add aliases you've verified are the same sign.
- `reports\missing_glosses.md` — glosses with no data; record them yourself
  later with `tools\record_sign.py` (section 6).
- `data\selected_clips.csv` + `data\vocab_resolved.json` — the training set
  definition. The model will know exactly these glosses, no more.

### 2.3 Extract keypoints (LONG — start it and leave it)

```powershell
python scripts\extract_keypoints.py
```

Runs MediaPipe over the selected clips (6,014 for the current 171-class
vocabulary) with all CPU cores. Measured: **~2 hours** for 5,490 clips on the
Ryzen 7 (a progress bar shows the live ETA). Safe to interrupt with Ctrl+C —
re-running resumes where it stopped, and re-runs after vocabulary edits only
extract NEW clips. Output lands in `data\keypoints-<hash>\` (the hash encodes
the extraction settings, so different settings can never mix).

Quality-gated clips (hands barely visible) are logged to
`reports\skipped_clips.csv` with reasons.

Optional afterwards: `python scripts\augment.py` sanity-checks the training
augmentations on a real clip (~5 s).

---

## 3. Training (on your RTX 5060)

```powershell
python train.py
```

- Measured on the RTX 5060: **~1–2 s per epoch** at batch 64 with mixed
  precision (keypoint sequences are tiny); the script prints the measured
  epoch time and total ETA after epoch 1. Early stopping typically fires
  around epoch 50–90 → **a few minutes** total (the 171-class run finished in
  ~2.5 minutes).
- If the GPU runs out of memory, the batch size halves automatically (you'll
  see a warning).
- Interrupted? Resume with `python train.py --resume runs\<your-run-folder>`.
- Each run gets its own `runs\YYYYMMDD-HHMM\` folder: checkpoints, reports,
  and a snapshot of the exact config/versions used.

Watch the training curves live (second PowerShell window):

```powershell
.\.venv\Scripts\tensorboard.exe --logdir runs
```

then open <http://localhost:6006>.

When training ends you get the honest verdict on the official signer-disjoint
test split — top-1 / top-3 / top-5, calibration error, confusion matrix —
against the targets (≥72% top-1, ≥90% top-3). If a target is missed, concrete
recommendations are printed; re-evaluate any time with
`python scripts\evaluate.py`.

## 4. Export + latency benchmark (~2 min)

```powershell
python scripts\export_model.py
python scripts\benchmark.py
```

Exports the best model (calibration baked in) to TorchScript + ONNX and
measures per-window latency on CPU and GPU against the 300 ms end-to-end
budget.

## 5. Live recognition

```powershell
signbridge run                 # gloss stream + LLM sentences
signbridge run --no-llm        # offline mode: joined top-1 glosses
signbridge run --speak         # also speak sentences (offline TTS)
```

Sign toward the webcam; recognized glosses print live with their top-3
candidates, and a ~1.2 s pause turns the utterance into an English sentence.
Q (in the preview window) or Ctrl+C quits. All thresholds are in
`config\inference.yaml`. LLM requests/responses are logged to
`logs\llm_requests.jsonl`.

### Demo mode (what live demos use)

Demo mode restricts recognition to the 20 glosses in `config\demo_vocab.yaml`
by masking the classifier's probabilities to that subset (logit masking,
renormalized) — emissions get far more stable because 150+ never-demoed
classes stop competing. To enable it, set in `config\inference.yaml`:

```yaml
demo:
  enabled: true
```

then run `signbridge run` as usual. Measured demo-mode accuracy for the default
model: **96.2%** (`python scripts\demo_eval.py --run runs\20260723-1455`).
NOTE: this figure is NOT comparable to the full-vocabulary 85.7% top-1 — in
demo mode the classifier only has to distinguish the demo subset, a far easier
task. Switch `demo.enabled` back to `false` for full-vocabulary recognition.

## 6. Missing glosses & personalization

Some target glosses aren't in ASL Citizen (see `reports\missing_glosses.md`).
Record them yourself (~2 min per gloss for 15 samples):

```powershell
python tools\record_sign.py --gloss EMERGENCY
python finetune.py
python scripts\export_model.py --run runs\<new-finetune-folder>
```

`finetune.py` continues from your best checkpoint, weights your recordings
higher, adds brand-new glosses to the vocabulary, and refits calibration. For
very few samples set `finetune.head_only: true` in `config\train.yaml`.

## 7. Sentence-level evaluation (the metric that matters)

```powershell
python eval\sentence_accuracy.py
```

Builds 40 scripted utterances from test-split videos, runs the full pipeline
(window → gate → emission → LLM), and reports exact-gloss-recovery and
GPT-judged semantic accuracy against the ≥90% target (~5–10 min, needs the
API key). `--mode per-clip` isolates vision+LLM from segmentation.

## 8. Unit tests

```powershell
python -m pytest tests -q
```

---

## Changing the vocabulary and retraining

1. Edit `config\vocab.yaml` (add/remove glosses in any category).
2. `python scripts\filter_vocab.py` — check the new coverage report; add
   aliases to `config\gloss_aliases.yaml` if suggested.
3. `python scripts\extract_keypoints.py` — only NEW clips are extracted;
   existing keypoints are reused.
4. `python train.py` → `python scripts\export_model.py` → done.

---

## Troubleshooting

**"py -3.12 is not recognized" / no Python 3.12.**
Install Python 3.12 from <https://www.python.org/downloads/>. This must be
fixed first — mediapipe has no wheels for Python 3.14.

**check_gpu.py fails with "no kernel image is available ... sm_120".**
The wrong PyTorch build is installed (plain PyPI instead of cu128). Fix:

```powershell
pip uninstall torch -y
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

**torch.cuda.is_available() is False.**
Either the CPU-only torch is installed (fix above), or the NVIDIA driver isn't
working — run `nvidia-smi`; if that fails, update the driver from nvidia.com.

**mediapipe fails to install or import.**
You're probably not in the 3.12 venv (`python --version` must say 3.12.x —
re-run `.\.venv\Scripts\Activate.ps1`). Import errors about protobuf/numpy
mean versions drifted: `pip install -r requirements.txt --force-reinstall`.

**Webcam: black window, "Cannot read from the webcam".**
Close Zoom/Teams/browser tabs using the camera. Check Settings → Privacy &
security → Camera → "Let desktop apps access your camera" is ON. External
camera? Try `--camera 1`. The code already falls back to the DirectShow
backend automatically.

**CUDA out of memory during training.**
Handled automatically (batch size halves with a warning). If it still dies,
set `train.batch_size: 16` in `config\train.yaml` and close other GPU apps
(games, browser hardware acceleration).

**Disk space.**
The dataset videos are the bulk (tens of GB). After extraction is complete and
training works, you can reclaim the space:
`python scripts\cleanup_videos.py --confirm` (PERMANENT — keeps only keypoints,
a few hundred MB; re-extraction would need a re-download).

**Training is very slow / using CPU.**
train.py prints the device at start. If it says CPU, fix the GPU install
(first two entries above).

**OpenAI errors / no sentences.**
Check `$env:OPENAI_API_KEY` is set in the SAME window. Network failures fall
back to joined glosses automatically; details land in
`logs\llm_requests.jsonl`. `--no-llm` removes the dependency entirely.
