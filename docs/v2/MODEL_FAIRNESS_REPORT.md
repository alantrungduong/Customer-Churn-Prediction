# Model Fairness and Segment Evaluation Report

- **Code:** `evaluation/segments.py` (`segment_table`, `fairness_summary`).
- **Results:** `<track>/final_segments_test.csv`, `final_fairness_test.json`, `kaggle/final_segments_external.csv`, `docs/v2/results/SEGMENT_EVALUATION.csv`.
- **Data:** locked test splits (one-time evaluation), at the operating threshold.
- **Segments:** age group, gender, contract, subscription, tenure group, spend group.
- **Per segment:** n, prevalence, mean predicted P, AUC, precision, recall with Wilson 95% CI, FPR with Wilson CI, FNR, positive (flag) rate and ECE. Segments with fewer than 200 rows are flagged `small_sample` and excluded from gap metrics. No segment fell below 200 in either test split.

## 1. Simulated track (n = 15,001; threshold 0.21)

| Attribute | Groups (min n) | Demographic parity diff. | Equal opportunity diff. (TPR gap) | Equalized odds diff. | AUC gap | Max group ECE |
|---|---|---|---|---|---|---|
| gender | 2 (7,470) | 0.0003 | 0.0005 | 0.0005 | 0.005 | 0.016 |
| age | 4 (2,848) | 0.0030 | 0.0009 | 0.0052 | 0.031 | 0.026 |
| contract | 3 (2,886) | 0.027 | 0.008 | 0.042 | 0.020 | 0.032 |
| subscription | 3 (3,772) | 0.003 | 0.002 | 0.005 | 0.019 | 0.019 |
| tenure | 4 (2,967) | 0.010 | 0.002 | 0.019 | 0.019 | 0.028 |
| spend | 4 (965) | see CSV | see CSV | see CSV | — | 0.052 (spend 900+, n = 965) |

**Interpretation**
- Gender and age are pure noise in the simulator, and the model treats them as such: parity gaps ≤ 0.005, overlapping CIs.
- The contract gap (flag rate 0.973 for Annual vs 1.000 for Monthly) reflects a **genuine risk difference** built into the simulator (contract enters `p_true`). It is not bias in the usual sense. Demographic parity is not an appropriate target when base rates truly differ.
- Group AUCs range from 0.645 to 0.682. Calibration within groups is good (ECE ≤ 0.032), except the smallest spend group (0.052).

## 2. Kaggle track (locked test, threshold 0.47)

| Attribute | Demographic parity diff. | Equal opportunity diff. | AUC gap |
|---|---|---|---|
| age | 0.560 | 0.0002 | < 1e-6 |
| gender | 0.186 | 0.0001 | < 1e-6 |
| contract | 0.540 | 0.0002 | < 1e-6 |

Large demographic-parity gaps with near-zero error-rate gaps mean the model faithfully reproduces very different churn base rates across groups. Examples are the rules age > 50 ⇒ churn, and Female churn rate 0.665 vs Male 0.492 in training. The labelling rules themselves are group-dependent. **If such a rule existed in real data, a protected attribute (gender) and age would be strong drivers of the decision. This would require a policy review before any use, regardless of error-rate parity.** External-file segments are in `final_segments_external.csv`.

## 3. Limitations

- These are descriptive diagnostics on synthetic data, **not a legal or regulatory fairness assessment**. No compliance is claimed.
- Only attributes present in the data are covered. Intersectional groups were not evaluated.
- Gap metrics compare the extreme groups only. Overlapping CIs (`tpr_gap_ci_overlap`) are reported to avoid over-interpreting noise.
