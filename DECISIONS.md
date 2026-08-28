# DECISIONS.md — judgment calls made during the build

Each entry records a spec ambiguity and the decision taken, so nothing is silent.

## Stage 1 — skeleton & configs

1. **File placement of `train.py` / `finetune.py`.** The spec prefixes data scripts
   with `scripts/` but writes `train.py` and `finetune.py` bare. They live at the
   repository root; everything else executable lives in `scripts/`, `tools/`, `eval/`.

2. **Keypoint feature set.** MediaPipe Holistic provides 33 pose + 2×21 hand
   landmarks. The "upper-body pose subset" is defined as 9 landmarks: nose,
   shoulders, elbows, wrists, hips (pose indices 0, 11, 12, 13, 14, 15, 16,
   23, 24). Hips are included because the spec's torso-center normalization
   needs them. Total 51 landmarks × (x, y) = 102 features/frame.
   z is dropped: MediaPipe z is noisy, and 2D keeps the model small and fast.

3. **Coordinate normalization.** Per frame: subtract the torso center (mean of the
   two shoulders and two hips), divide by shoulder width (distance between
   shoulders). If shoulders are missing in a frame, the last valid scale/center is
   reused; if never seen, the frame is invalid for the quality gate.

4. **Python version.** Only Python 3.14 is currently installed (`py -0p`).
   mediapipe has no 3.14 wheels; README's first troubleshooting entry instructs
   installing Python 3.12 from python.org, and setup uses `py -3.12 -m venv .venv`.

5. **Pinned versions.** mediapipe 0.10.21 (last release with the Holistic
   solution, Python 3.12 wheels), numpy 1.26.4 (mediapipe-compatible, also fine
   with torch cu128), protobuf 4.25.8 (mediapipe requires >=4.25.3,<5).
   torch is intentionally NOT in requirements.txt — it must come from the cu128
   index (two-step install documented in README).

6. **Alias map policy (user adjustment).** `config/gloss_aliases.yaml` may only map
   a vocab word to glosses that actually appear in the ASL Citizen split CSVs.
   `filter_vocab.py` validates every alias target and reports invalid ones; it
   never invents aliases. Unmatched vocab words are listed in the coverage report
   with near-miss suggestions (same-prefix / substring CSV glosses) so the user
   can add aliases manually. The shipped aliases file therefore starts EMPTY of
   guesses: it contains only commented examples until coverage output confirms
   real targets.

7. **Config hash for extraction.** SHA-256 over the canonical JSON of the
   extraction-relevant parameters (landmark set, detection confidences,
   quality-gate values, normalization choices); first 8 hex chars name the output
   directory `data/keypoints-<hash8>`.

## Stage 2 — data pipeline

8. **`scripts/augment.py` role.** The spec requires augmentation *on-the-fly in the
   DataLoader*, so the implementation lives in `signbridge/augment.py` (imported by
   the Dataset). `scripts/augment.py` is a preview/self-test CLI that applies each
   augmentation to a real extracted clip and prints shape/level sanity checks —
   satisfying the "scripts/augment.py" deliverable without duplicating logic.

9. **Selection file contract.** `filter_vocab.py` writes
   `data/selected_clips.csv` (video file, gloss label after variant folding,
   split) and `data/vocab_resolved.json` (training vocabulary = covered targets in
   sorted order, plus variant/alias mappings). `extract_keypoints.py` and
   `train.py` consume these; the model head is sized from `vocab_resolved.json`
   only — classes without data can never exist.

## Stages 4–7 — export, realtime, LLM, sentence eval

11. **Exports output calibrated probabilities.** The TorchScript/ONNX graphs
    bake in softmax(logits / T) so every consumer gets calibrated confidences
    with zero extra steps; export.json carries vocab/temperature/seq-len.

12. **LLM JSON robustness.** Requests use `response_format={"type":
    "json_object"}` AND defensive parsing (code fences, stray prose, wrong
    lengths), because the spec demands parse-retry-fallback behavior
    regardless of API guarantees. temperature=0 for deterministic choices.

13. **Sentence eval modes.** The spec's "test-split videos concatenated per
    utterance" is implemented literally as the DEFAULT `--mode stream`:
    per-clip keypoints are concatenated and pushed through the same sliding
    window + motion gate + emission logic as realtime, so segmentation errors
    count. `--mode per-clip` classifies each clip separately (one position per
    clip), isolating vision+LLM quality from segmentation — useful when
    diagnosing which stage loses accuracy.

14. **Utterance templates.** The 40 scripted utterances use only glosses with
    ASL Citizen coverage; at runtime any template word without test-split clips
    is substituted by a seeded random covered gloss (and the substitution is
    recorded in the report), so the script still yields 40 utterances if
    coverage changes.

## Phase 2 — Sem-Lex merge

32. **Stage 6 multi-task phonological variant: NOT adopted (2026-07-30).**
    Implemented additively behind `model.multitask` (default false): 13
    auxiliary heads (features with >=65% coverage; Spread, Spread Change,
    Second Minor Location, Nondominant Handshape excluded at 38-44%), masked
    CrossEntropy(ignore_index=-1) so the 2,867 unannotated ASL Citizen clips
    contribute to the gloss loss only, aux_loss_weight 0.2. Auxiliary heads
    are training-only scaffolding — only the base model is checkpointed, so
    export/eval/realtime paths are untouched.
    Result vs the single-task merged model (spec 6.4 adoption test, same
    unchanged ASL Citizen test split): top-1 90.8% -> **89.2% (-1.6)**,
    macro per-class 91.3% -> 89.8%. It does NOT beat single-task, so it is
    not adopted. It did improve top-3 (97.0% -> 97.6%), top-5, calibration
    (ECE 0.034 -> 0.027) and demo mode (97.7% -> 98.1%) — the representation
    got better-ordered but less precise at rank 1.
    Spec 6.3 low-sample check — the paper's central claim does NOT reproduce
    here: classes with <20 training samples went 82.0% -> 81.9% (-0.2), and
    the losses grew with sample count (50-99: -2.5; >=100: -2.7). Likely
    because the merge already lifted the median class from 15 to 53 samples,
    removing the sparse-data regime the technique targets.
    Safety verification (user requirement): after all Stage-6 edits, the
    baseline model re-evaluated to exactly 85.7%/95.3%/97.0%, ECE 0.0320,
    demo 96.2% — identical to before — and 121 tests pass, including asserts
    that forward() is unchanged by the forward_features refactor, the wrapper
    is indistinguishable from the base model, aux heads never enter the
    checkpoint, and the masked loss ignores unannotated clips exactly.

31. **Capacity experiment rejected (2026-07-30).** 7.22M variant (d_model 384 /
    6 layers / ff 768) vs the 2.19M model on identical merged data:
    top-1 90.0% vs 90.8%, top-3 96.8% vs 97.0%, ECE 0.038 vs 0.034, CPU
    1.70 -> 5.04 ms/window (ONNX 0.95 -> 3.24). The larger model is worse AND
    3x slower, so it is not adopted (user rule: adopt only if it beats the
    smaller model). Conclusion: 2.18M was not the bottleneck even at 4.5x
    data — the extra capacity memorized rather than generalized. Both variants
    remain far inside the 300 ms budget, so latency was never the binding
    constraint. Run kept at runs/20260730-2212 for reference.

30. **Phase-2 merge: large accuracy win, but gate 5.4 fails; 171 baseline
    stays default (2026-07-30).** Merged training pool = ASL Citizen train +
    Sem-Lex train+val (namespaced, R3-verified); val and test = ASL Citizen,
    unchanged.
    - 171-merged (runs/20260730-2158): test top-1 85.7% -> **90.8%**, top-3
      95.3% -> 97.0%, top-5 97.0% -> 98.0%, ECE 0.032 -> 0.034, demo mode
      96.2% -> 97.7%, macro per-class 86.2% -> 91.3%. 83 original classes
      improved >5 pts; **15 regressed >5 pts (gate: <=10) -> FAIL**.
    - 250-merged (runs/20260730-2226): top-1 89.2%, demo 99.3%, but 24
      original classes regressed >5 pts -> FAIL.
    - Cross-corpus (5.3): baseline vs merged on semlex_test (n=2052, SEEN
      signers — Sem-Lex is not internally signer-disjoint) 71.3% -> 85.3%;
      on our own semlex_unseen holdout (n=337, TRUE unseen signers)
      84.0% -> 90.2% top-1 / 92.0% -> 96.7% top-3. Strongest evidence the
      merge generalizes rather than memorizes; n=337 makes the exact figure
      soft.
    - Per spec 5.4 neither merged model becomes default and Stage 5.6 (fold
      Sem-Lex test into training) does NOT run. No rescue trims proposed.
    - Honest caveat (spec 5.5): per-class test n is 11-26, so ±4-8 pt swings
      are noise. 8 of the 15 regressions sit inside that band (EASY -9.1 ...
      GO -7.7); 7 are larger and real (TODAY -36.4, CREATE -27.3, EXAMPLE
      -25.0, SHOULD -25.0, MESSAGE -21.4, THANK-YOU -20.0, INTRODUCE -16.7).
      This is context, NOT grounds to call the gate passed.
    - Both merged models are exported and switchable via
      config/inference_merged171.yaml and config/inference_merged250.yaml.

29. **Fine-tune replay-mix gap fixed (2026-07-24).** Personal recordings are
    model-independent by design (universal keypoint format, no vocab/model
    reference; verified). But finetune.py's anti-forgetting replay loaded base
    training clips via the ASL-Citizen-only index path, so fine-tuning a
    future MERGED model would have silently replayed only ASL Citizen data.
    Fixed: finetune.py now mirrors train.py's manifest awareness — a
    manifest-trained base model replays its own merged pool. 110 tests pass.

28. **Capacity experiment queued (2026-07-24, user instruction).** After the
    171-merged model is trained and gated: train a larger variant on the SAME
    merged data — d_model 384 / 6 layers / ff 768 = 7.22M params (verified;
    the "2x width" option at d_model 512 measures 8.57M and busts the 8M
    budget, so 1.5x width + 2 layers is the chosen shape). Compare on the
    unchanged ASL Citizen test split; report params, top-1/top-3, and CPU
    ms/window for both; adopt only if it beats the 2.19M model AND meets the
    CPU latency budget. Config: train_merged_large.yaml.

27. **Stage 2 judgment calls (2026-07-24).**
    (a) ASL Citizen keypoints are NOT re-extracted: identical extraction
    settings would reproduce byte-identical output at ~2 h cost. Instead the
    merged manifest carries a per-row `kp_dir` column — ASL Citizen rows point
    at the existing keypoints-ba2f62e9, Sem-Lex rows at the new
    keypoints-semlex-7c947fcd (merge params in the hash, spec 2.3's
    never-mix guarantee preserved: the old directory is untouched and the new
    one contains only Sem-Lex output).
    (b) The manifest covers the 250-class superset (user instruction: extract
    once); each training run filters rows by its own vocab file
    (vocab_resolved.json = regenerated 171, vocab_resolved_250.json =
    preserved copy of the trim-era file).
    (c) VIDEO decision implemented as a normalized-key exclusion (FILM) in
    signbridge/merge.py, unit-tested.
    (d) Unseen-signer holdout: the 9 smallest-contribution Sem-Lex signers
    (477 clips, 5.0% of the Sem-Lex gain) are excluded from training AND from
    the semlex_test role, forming the `semlex_unseen` evaluation set. Their
    test-split clips also route to semlex_unseen so no signer straddles
    evaluation sets.
    (e) Timestamp sidecars (<id>.ts.npy, decoder ms per kept frame) are
    written for every Sem-Lex clip; nothing reads them by default (VFR A/B
    option without re-extraction).

26. **Stage 1 judgment calls (2026-07-24, inspection only — no keypoints
    written, nothing of run 20260723-1455 touched).**
    (a) Vocabulary source: runs/20260723-1455's snapshot files_*.csv (the
    authoritative 171-class mapping), NOT data/vocab_resolved.json, which
    still reflects the abandoned 250-trim. Stage 2 must regenerate
    vocab_resolved for the 171 vocabulary before any training.
    (b) Sem-Lex labels were normalized for ANALYSIS by mapping underscores to
    hyphens before the shared normalize_gloss; Stage 2 will instead add '_'
    to the shared normalizer's strip set (with unit tests) so there is one
    normalizer, per R2.
    (c) Mirroring probe method: per-clip dominant hand = hand with larger
    mean landmark displacement over up to 90 frames, 200 clips/corpus.
    Result: no mirroring (72.5% vs 65.5% right-dominant).
    (d) Sem-Lex metadata hygiene found: 2,100 duplicated asllex video_ids
    (dedupe, keep one), 70 videos with CONFLICTING labels (exclude), 715
    videos listed in both train and val (harmless for us — both pool into
    training), 2,523 train asllex videos missing on disk (proceed without).
    (e) Sem-Lex is NOT internally signer-disjoint (33/44 signers span its
    splits) — contradicts the phase spec's premise; only affects Stage 5.3's
    interpretation (its number measures cross-corpus, not unseen-signer,
    generalization). ASL Citizen signer-disjointness is unaffected.
    (f) VFR: Sem-Lex .webm confirmed variable-frame-rate with unreliable
    CAP_PROP_FPS/FRAME_COUNT; our pipeline never reads those properties
    (audited). Index-based resampling is the only VFR-sensitive step;
    proposal for Stage 2 (gated): store per-frame POS_MSEC timestamps during
    extraction so timestamp-aware resampling can be A/B measured without
    re-extraction; primary training keeps the unchanged policy.

25. **250-class trim: regression gate also failed; 171 stays default
    (2026-07-23).** runs/20260723-1806 (250 classes, settings frozen): top-1
    82.2%, top-3 93.7%, ECE 0.037 — but 81 original classes regressed >5 pts
    (gate: <=25). Diagnosis is mixed: surviving new-class collisions
    (YES->BATHROOM, TWO->SEE, WAIT->FIRE — fist/V-hand/wiggle neighbors) AND
    run-to-run training variance on original pairs (GO->ANSWER x9, TODAY->NOW
    are 171-internal confusions that this run's init lost). All trim-selection
    and demo-swap numbers are optimistically biased: classes were chosen BY
    test-set per-class accuracy and then evaluated on the same test set.
    Outcome per user instruction: no further trims; both models exported and
    switchable; inference.yaml pinned to the 171 export as active default;
    config/inference_250.yaml + config/demo_vocab_250.yaml (demo-mode 98.9%,
    same bias caveat) run the 250 model on demand. Vocabulary work stops here;
    next session: personal recording + finetune (incl. THANK-YOU).

23. **307-class expansion: gates failed, not shipped (2026-07-23).** Trained
    runs/20260723-1743 (307 classes, settings frozen): top-1 80.7% (floor 80%
    — passed) but 77 original classes regressed >5 pts (gate: <=10) and demo
    mode dropped 94.0%->92.0% (must-not-be-worse). NOT exported; realtime
    stays on the 171-class export (runs/20260723-1455). Diagnosis: 40% of
    original-class test errors are absorbed by new classes; predicted
    confusions materialized (HEAR<-LISTEN -33 pts, HAVE<-TIRED, ABOUT<-WHEN,
    THIRSTY<-TELL, HERE<-WHAT). 19 new classes score <60% themselves
    (worst: SHARE 8%, INVITE 23%, BETWEEN 25%). Next step: ~250-class trim
    proposal pending user approval.

24. **Demo vocab swaps (2026-07-23).** Measured on the 171-class run:
    THANK-YOU 60% -> WELCOME 88%, GOOD 67% -> BETTER 100%, BAD 67% -> WRONG
    100%. ME kept at 80% despite the swap threshold (only first-person
    pronoun; demo sentences need it). Demo-mode overall: 94.0% -> 96.2%.

22. **Sentence-eval findings + LLM prompt tightening (2026-07-23).** First
    sentence-level run missed the 90% target badly (stream 25% semantic,
    per-clip 50%). Per-position analysis (160 positions): classifier fine
    (top-1 87.5%, truth-in-top-3 97.5%) but the LLM was a NET NEGATIVE
    (82.5% resolved, 8 harmful overrides incl. replacing a 1.00-confidence
    candidate with a 0.00 one, 0 helpful recoveries). Cause: the prompt let
    the model rewrite the utterance into whatever read fluently. Fix: strict
    override rules in the system prompt (default to top-1; calibrated >=0.9
    only overridable if grammatically impossible; never pick <0.02; prefer
    awkward-but-faithful over fluent invention). Result: exact 45%->55%,
    harmful overrides 8->4. Remaining gap is mostly the classifier being
    confidently wrong on related sign pairs (NOW/TODAY, YOU/WHO, GO/FAST):
    truth at ~0.01 in top-3 is unrecoverable by design once low-confidence
    picks are (correctly) forbidden. See the final report for recommendations.
    Note: stream mode abuts isolated clips with no natural inter-sign pauses,
    so it is harsher than live signing, where utterance segmentation gets real
    pauses; treat per-clip as vision+LLM accuracy and stream as a lower bound.

19. **Latency findings and tuning (2026-07-23).** Measured with
    scripts/latency_probe.py on idle hardware: camera read 1.9 ms, MediaPipe
    31.8 ms/frame => 28.3 fps effective, classifier 1.7 ms/window. The
    perceived 1-2 s sign->gloss delay is dominated by the 32-frame buffer
    spanning ~1.1 s of history (the finished sign must displace old frames
    before confidence clears the threshold), not by compute. Changes:
    classification_stride 5->3 (cadence 177->106 ms, K-confirmation
    354->212 ms; inference is cheap so extra windows cost nothing), K kept at 2
    (K=1 would worsen false latches like the observed GIVE repeat), and
    sequence_length 24 adopted (below). `signbridge run` now displays live
    pipeline FPS (overlay + console) so an FPS collapse is visible immediately.

20. **sequence_length 24 adopted over 32 (2026-07-23).** Head-to-head on the
    171-class data, signer-disjoint test split: seq-24 85.7% top-1 / 95.3%
    top-3 (ECE 0.032) vs seq-32 84.8% / 95.1% (ECE 0.035). seq-24 is more
    accurate AND cuts the realtime window span 25% (~0.85 s at 28 fps).
    Exception: the VIDEO class scores 68.4% at seq-24 vs 81.6% at seq-32.

21. **Alias merge verdicts (2026-07-23, per-class on seq-24 run).** No dataset
    gloss is claimed by two targets. Aliased classes: GOODBYE/SCHEDULE/WORRIED/
    AFRAID/EMPLOYEE/FALSE/MESSAGE 100%, FOOD 96%, ONLINE 92%, MANAGER 92%,
    TASK 83%, STORE 77%, RECEIVE 69%, VIDEO 68%. All aliases kept: overall
    top-1 stayed flat (85.9% at 157 classes -> 85.7% at 171) so no merge harms
    the rest of the model, and dropping an alias would make its word
    unrecognizable (0%). Watch item: VIDEO<-FILM+MOVIE1+MOVIE2 is the weakest
    (three visually different signs in one class); if live use shows VIDEO
    confusion, narrow it to MOVIE1+MOVIE2 at the next retrain.

18. **Export fixes on torch 2.11 (2026-07-23).** (a) `torch.jit.trace` raised a
    spurious TracingCheckError because nn.TransformerEncoder selects different
    (numerically identical) internal fast-path branches between invocations;
    traced with `check_trace=False` and instead verify correctness by comparing
    outputs on zero and random inputs (TorchScript and ONNX both match). (b)
    torch 2.11's ONNX exporter requires the `onnxscript` package; added
    `onnxscript==0.7.1` to requirements.txt.

17. **Quality-gate ratio measured over the active span (2026-07-23).** The 8-clip
    extraction smoke test gated out 4/8 clips with hand ratios of 20–35%.
    Diagnosis on a rejected clip (14154575310664197-NICE.mp4): 103 frames total,
    hands detected in 33 — but ALL within frames 22–64, a 77% ratio inside that
    active span. ASL Citizen clips simply have long idle lead-in/lead-out with
    hands resting out of view; detection during the sign itself is fine. The
    spec's 40% hand-frame gate is therefore applied to the active span (first to
    last frame with a detected hand), not the raw clip length; a clip with zero
    hand frames is rejected as no_hands_detected. The ≥8-valid-frames rule is
    unchanged. This changed the extraction config hash (version 2), so keypoints
    land in a fresh folder; the smoke-test folder and its skipped_clips.csv
    (recorded under the old gate) were deleted before the full run.

16. **Python 3.14 + mediapipe: tested and rejected (2026-07-23).** `pip install
    mediapipe` on Python 3.14 succeeds (0.10.35; only 0.10.30+ have 3.14
    wheels), and `import mediapipe` works — but every 3.14-compatible version
    has REMOVED the legacy `mediapipe.solutions` API (verified:
    `AttributeError: module 'mediapipe' has no attribute 'solutions'`; only
    `mediapipe.tasks` remains). The pipeline's Holistic-based extraction
    therefore cannot run on 3.14 without a rewrite to the Tasks API (separate
    .task model downloads, experimental HolisticLandmarker). Decision: keep the
    spec's `py -3.12` venv with mediapipe 0.10.21, which still ships Holistic.

15. **YAML boolean pitfall (bug found & fixed during verification).** Unquoted
    `YES`/`NO` in vocab.yaml parse as YAML 1.1 booleans and silently became
    TRUE/FALSE, shrinking the vocabulary to 194 and dropping YES/NO entirely.
    Fixed by quoting `"YES"/"NO"/"TRUE"/"FALSE"` in vocab.yaml; `load_vocab`
    now raises a loud error on any boolean entry (unit-tested).

10. **Frame cap during extraction.** Clips are read at native FPS with no
    resampling at extraction time; resampling to `sequence_length` happens at
    training/inference time. This keeps extracted data reusable when
    `sequence_length` changes (spec: 32→48/64 without code edits). Frames beyond
    400 per clip are truncated (ASL Citizen clips are a few seconds; 400 is a
    safety bound against corrupt files).
