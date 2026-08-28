# SignBridge — Phase 2: Sem-Lex Merge (data expansion, no regressions)

## Current state (do not break any of this)
The project currently ships a 171-class model: run `20260723-1455`, test top-1
85.7% / top-3 95.3% on the signer-disjoint ASL Citizen test split, ECE 0.032,
demo mode 96.2%, seq-24, stride 3, K=2, active-span quality gate, 1.7 ms/window.
This is the known-good configuration and the fallback for the hackathon.

## Objective
Merge the Sem-Lex Benchmark into training to raise accuracy by increasing
samples per class and signer diversity. Success is measured ONLY as an
improvement on the unchanged ASL Citizen signer-disjoint test split. If the
merge does not beat 85.7% top-1 / 96.2% demo mode, we keep the current model.

## Non-negotiable constraints
1. Never overwrite, delete, or repoint anything belonging to run
   `20260723-1455` or any other existing export.
2. Every new model goes in its own `runs/` directory with its own inference
   config. The default config changes only after a model passes its gates.
3. Maintain a model registry table in README.md: model name, class count,
   training corpora, test top-1/top-3, demo-mode accuracy, personalized
   (yes/no), and the exact command to run it. Keep it current after every run.
4. The ASL Citizen test split stays untouched and is the primary benchmark for
   every comparison in this phase.
5. Keep seq-24, stride 3, K=2, the active-span gate, existing aliases, and the
   augmentation policy unchanged unless a change is explicitly gated and
   measured. Only the training data changes.
6. If any stage produces an ambiguous or surprising result, STOP and report
   rather than proceeding with a guess. Record every judgment call in
   DECISIONS.md.

## Data layout (as downloaded, on disk)
```
<semlex_root>/
  train/   sem-lex-train-videos.tar.gz   (51,029 videos)
  val/     sem-lex-val-videos.tar.gz     (18,025 videos)
  test/    sem-lex-test-videos.tar.gz    (15,514 videos)
  semlex_metadata.csv                    (~12 MB)
```
Video files are named by opaque `video_id` only (e.g. `00bGHpt2J4OperkgznCU`)
with NO gloss in the filename. The gloss comes exclusively from the metadata
file. Confirm the actual file extension after extraction and handle files with
and without extensions.

## Metadata schema (observed) and mandatory handling rules
Columns observed: an unnamed index column, then `video_id`, `signer_id`,
`duration`, `split`, `label`, `label_type`, followed by 16 phonological feature
columns (Handshape, Selected Fingers, Flexion, Flexion Change, Spread, Spread
Change, Thumb Position, Thumb Contact, Sign Type, Path Movement, Repeated,
Major Location, Minor Location, Second Minor Location, Contact, Nondominant
Handshape, Wrist Twist) and `SignBank Reference`. There may be additional
columns beyond the visible range — enumerate ALL columns before doing anything.

Rules that MUST be implemented:

R1. **label_type filtering.** Use only rows where `label_type == "asllex"`.
    - `signbank` rows have numeric labels (e.g. 963, 2744) — not words. Exclude.
    - `freetext` rows are unlemmatized descriptions (e.g. "selfie", "chills") —
      the same sign may receive different free-text labels, so they are not
      reliably lemmatized. Exclude by default.
    - Report counts for each label_type and how many rows each rule excluded.

R2. **Gloss normalization must unify both corpora's conventions.** Sem-Lex uses
    lowercase with underscores and `_N` variant suffixes (`eat_1`, `dark_2`,
    `long_time`, `dining_room`, `not-cooperate`, `leave_alone`); ASL Citizen
    uses uppercase concatenation with attached variant digits (`EAT1`, `SHOP2`,
    `WASHHANDS`, `DONTLIKE`). Normalize BOTH sides identically: uppercase, then
    strip underscores, hyphens, apostrophes, and spaces. Verify that this maps
    `eat_1` → `EAT1` and `long_time` → `LONGTIME`. Then apply the existing
    variant-suffix-stripped matching so `dark_1`/`dark_2` can also match a
    variant-less ASL Citizen `DARK`. Reuse `signbridge/vocab.py` — do not write a
    second, divergent normalizer.

R3. **Signer ID namespacing — CRITICAL.** Sem-Lex `signer_id` is an integer
    (42, 57, 84…); ASL Citizen participants are `P42`, `P57`… These are
    DIFFERENT PEOPLE. Namespace every signer as `semlex_<id>` and
    `aslcitizen_<id>` before any split logic. A collision here would silently
    destroy signer-disjointness and inflate every metric. Add a unit test that
    asserts no signer identifier appears in more than one corpus namespace and
    no test-split signer appears in training.

R4. **Split handling.** Sem-Lex has its own `split` column with its own
    signer-disjoint design. For this phase:
    - Sem-Lex `train` + `val` rows → added to OUR training pool.
    - Sem-Lex `test` rows → held out initially for a cross-corpus evaluation
      (see Stage 5), NOT used in training until that evaluation is recorded.
    - The ASL Citizen splits stay exactly as they are. ASL Citizen test clips
      must never enter training under any circumstance.

R5. **Duration.** `duration` appears to be milliseconds (observed range roughly
    767–5210). Confirm the unit. Flag very short clips (<800 ms) — combined with
    frame rate they may yield too few frames for a 24-frame window. The existing
    quality gate should catch them; report how many are rejected for this reason.

## Stage 1 — Inspection and join feasibility (STOP and report before Stage 2)
Do NOT extract any keypoints during this stage.

1.1 Enumerate every column in semlex_metadata.csv, with dtypes and null counts.
    Explicitly state whether any ASL-LEX **code** column exists (a code like
    `J_03_030` matching ASL Citizen's `ASL-LEX Code` column). If it exists, the
    join is code-to-code and is preferred. If it does not, the join is
    normalized-word matching per R2 — say so plainly rather than assuming.
1.2 Report row counts by `label_type` and by `split`, the number of distinct
    signers, distinct labels, and samples-per-label distribution (min, median,
    max, and how many labels have <5 and <10 samples).
1.3 Match my current training vocabulary against Sem-Lex's asllex labels and
    report, per class: current ASL Citizen sample count, Sem-Lex samples gained,
    and resulting total. Summarize: how many of my classes gain ≥10 samples,
    how many gain nothing, and the median samples/class before vs after.
1.4 Report ambiguous matches — any case where one of my classes matches more
    than one Sem-Lex label, or one Sem-Lex label matches more than one of my
    classes. List them for my manual confirmation; never auto-merge an ambiguous
    pair.
1.5 Verify the videos on disk: for the asllex rows, confirm each `video_id` has
    a corresponding file, report missing/extra files, the observed file
    extension, and a sample of resolution and frame-rate values across at least
    200 randomly sampled clips from each split.
1.6 **Mirroring / handedness check (critical edge case).** Sem-Lex and ASL
    Citizen were recorded with different capture software; if one corpus mirrors
    the webcam feed and the other does not, left/right hand assignments will be
    systematically flipped and merging would poison training. Test this
    empirically: extract keypoints from ~200 clips per corpus, compute the
    distribution of dominant-hand side (which hand is more active), and compare.
    A large asymmetry between corpora indicates mirroring — report it and stop
    for my decision rather than silently flipping anything.
1.7 Recommend GO or NO-GO with reasoning. If fewer than half my classes gain
    meaningful samples, say so and recommend skipping the merge.

## Stage 2 — Merge plan (after my approval of Stage 1)
2.1 Produce `data/merged_manifest.csv` with one row per selected clip:
    corpus, namespaced signer id, source split, video path, matched target
    class, normalized gloss, and (for Sem-Lex) the 16 phonological feature
    values where present.
2.2 Report final per-class counts and the imbalance ratio. If any class now has
    fewer than 40% of the median count, apply the existing class-balancing
    policy and log the weights.
2.3 Preserve reproducibility: the merge parameters go into the config hash so
    keypoint outputs land in a distinct `data/keypoints-<hash8>/` directory and
    can never mix with the existing ASL Citizen-only keypoints.

## Stage 3 — Keypoint extraction
3.1 Extract only the clips in the merged manifest (not the whole corpus).
3.2 Use the SAME MediaPipe configuration, landmark subset, normalization
    (shoulder width + torso center), zero-masking, and resampling as the
    existing pipeline. Do not use Sem-Lex's provided pose files — their keypoint
    format differs from ours and mixing two conventions in one training set
    would corrupt the data. Note this decision in DECISIONS.md.
3.3 Apply the active-span quality gate, but first VERIFY it behaves correctly on
    Sem-Lex clips: unlike ASL Citizen, Sem-Lex clips are tightly segmented with
    little idle lead-in/lead-out (participants toggled the webcam per sign).
    Report the skip rate per corpus separately. If Sem-Lex skip rate differs
    sharply from ASL Citizen's, investigate before proceeding.
3.4 Handle unreadable/corrupt videos gracefully (some files may fail to decode);
    log them to `reports/unreadable_clips.csv` and continue.
3.5 Resumable, multiprocessing (Windows-safe), progress + ETA, and a per-corpus
    summary at the end.

## Stage 4 — Training
4.1 Train with the existing architecture and hyperparameters. Splits:
    - Train: ASL Citizen train + Sem-Lex train + Sem-Lex val (namespaced)
    - Val: ASL Citizen val
    - Test: ASL Citizen test (UNCHANGED — primary benchmark)
4.2 Refit temperature scaling; report ECE before/after.
4.3 Timestamped run directory with the full reproducibility snapshot, including
    which corpora and how many clips from each contributed.
4.4 Because merged data may shift optimal training length, report whether early
    stopping triggered and at which epoch; if it stops much earlier or later
    than the 171-class baseline, note it.

## Stage 5 — Evaluation and gates
5.1 Primary comparison, on the unchanged ASL Citizen test split:
    merged model vs 171-class baseline — top-1, top-3, top-5, ECE, macro
    per-class accuracy, and the count of classes that regressed by >5 points.
5.2 Demo-mode accuracy with the existing demo_vocab.yaml.
5.3 **Cross-corpus generalization (do this before folding in Sem-Lex test):**
    evaluate the merged model on the held-out Sem-Lex test split (unseen
    signers from a different corpus) and report top-1/top-3. Also evaluate the
    171-class baseline on the same set. This tells us whether the model
    generalizes across corpora, not just across signers within one corpus —
    report both numbers plainly, including if the result is unflattering.
5.4 GATES — the merged model becomes the new default ONLY if ALL hold:
    - test top-1 ≥ 85.7% (the baseline)
    - demo mode ≥ 96.2%
    - ≤ 10 of the original classes regress by >5 points
    If any gate fails, report the numbers, keep the 171-class model as default,
    and do not propose speculative rescue trims.
5.5 Note honestly in the report that per-class test n is small (11–26 for many
    classes), so single-class swings of ±4–8 points are noise; judge on
    aggregate metrics, not individual classes.
5.6 If the gates pass, fold the Sem-Lex test split into training and retrain
    once more for the final model (its cross-corpus number has already been
    recorded and must not be re-reported afterwards).

## Stage 6 — Accuracy improvement, evidence-backed (gated experiment)
The Sem-Lex metadata contains 16 phonological feature annotations per sign. The
Sem-Lex paper reports that training gloss recognition jointly with phonological
feature recognition raises top-1 from 67.7% to 71.3%, with the largest gains on
classes that have few training samples (62.2% → 68.2% at 4 samples) — which is
exactly our sparse-data regime.

6.1 Implement this as an OPTIONAL multi-task variant behind a config flag:
    the shared encoder plus the existing gloss head, plus auxiliary heads for
    the phonological features. Use a masked loss so clips without annotations
    (all ASL Citizen clips, unless features can be propagated via a shared
    ASL-LEX identifier) contribute only to the gloss loss.
6.2 If a reliable ASL-LEX identifier link exists (from Stage 1.1), consider
    propagating ASL-LEX phonological annotations to ASL Citizen clips so the
    auxiliary supervision covers both corpora — but only if the link is exact,
    never heuristic.
6.3 Train the multi-task variant, apply the SAME gates as 5.4, and report
    per-class accuracy specifically for low-sample classes (fewer than 20
    training samples) so we can see whether it helps where the paper says it
    should. Keep the auxiliary loss weight configurable and report the value
    used.
6.4 Do not adopt this variant unless it beats the single-task merged model on
    the primary benchmark. Report both either way.

## Deferred work (do not do now, but keep compatible)
I will record personal samples with `tools/record_sign.py` and fine-tune LATER,
after the merge settles. Therefore:
- Confirm and preserve that recorded samples are stored independently of any
  specific model or vocabulary, so the same recordings can fine-tune whichever
  base model wins.
- Confirm `finetune.py` can grow the output layer if the merged model's class
  count differs, and that it works against any run directory I point it at.
- Add a unit test covering fine-tuning against a base model whose class count
  differs from the recorded gloss set.

## Reporting
After each stage, report: what ran, the measured numbers, what surprised you,
what you decided and why, and what you recommend next. Never present a number
without saying which split it came from and whether any selection step used
that same split (i.e. flag optimistic bias). Update README.md's model registry
and DECISIONS.md as you go.

Begin with Stage 1 only, then stop and report.