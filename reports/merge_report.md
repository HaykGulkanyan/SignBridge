# Merge report

Generated: 2026-07-24T22:45:12

## 171-class training pool
- training clips: 11593 (aslcitizen 2867, semlex 8726)
- per-class: min 11, median 53, max 426
- imbalance ratio (max/min): 38.7
- classes below 40% of median: 13 -> balancing fires: True

### Weights for the no-gain classes (sampler weight = median/count):
- CHILD: count 15, weight 3.05
- CLOSE: count 17, weight 2.69
- HUNDRED: count 14, weight 3.27
- PHONE: count 11, weight 4.16

### 15 largest balancing weights:
- PHONE: count 11, weight 4.16
- HUNDRED: count 14, weight 3.27
- CHILD: count 15, weight 3.05
- CREATE: count 15, weight 3.05
- CLOSE: count 17, weight 2.69
- HE: count 17, weight 2.69
- EMPLOYEE: count 18, weight 2.54
- CONGRATULATIONS: count 19, weight 2.41
- PROJECT: count 19, weight 2.41
- SHOULD: count 19, weight 2.41
- TASK: count 19, weight 2.41
- FOUR: count 21, weight 2.18
- TRUE: count 21, weight 2.18
- CLIENT: count 22, weight 2.08
- EMAIL: count 23, weight 1.99

## 250-class training pool
- training clips: 15933 (aslcitizen 4149, semlex 11784)
- per-class: min 11, median 50, max 426
- imbalance ratio (max/min): 38.7
- classes below 40% of median: 20 -> balancing fires: True

## Roles
role
train            15933
test              3482
semlex_test       2880
val               1057
semlex_unseen      477

## Sem-Lex cleaning
{
  "total_rows": 91148,
  "non_asllex_excluded": 25994,
  "conflicting_label_videos_excluded": 70,
  "duplicate_rows_dropped": 2131
}

## Unseen-signer holdout: signers [32, 74, 26, 24, 27, 76, 43, 12, 15] (477 clips withheld from training)

Ambiguous Sem-Lex labels excluded pending decision: none
Sem-Lex missing on disk (dropped): 682
Sem-Lex-test signers also present in training (seen-signer transfer caveat): 0