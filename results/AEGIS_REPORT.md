# AEGIS Evaluation Report (Generated Deterministically)

## 1. Dataset & Eligibility Summary
- Combined CDMs: 189285 across 15321 unique events (`event_uid`).
- Raw `event_id` collision fixed: 2167 integer IDs overlapped between train and test CSVs; namespaced into `train_*` / `test_*` (`0` UID overlap).
- Eligible train events (`>= 1` CDM at `T >= 2.0d` AND final CDM `< 1.0d`): 8293 (66 dangerous, 0.796%).
- Eligible holdout test events (`test_data.csv` + `test_data_private.csv`): 2167 (150 dangerous, 6.922%).

## 2. Test Holdout Scoreboard (AEGIS vs Baseline A, 95% Event-Bootstrap CIs)
| Metric | Baseline A (Latest Risk >= -6) | AEGIS |
| --- | --- | --- |
| Recall (dangerous) | 0.7667 [0.6994, 0.8322] | 0.7667 [0.6927, 0.8311] |
| Missed dangerous events | 35.0000 [24.0000, 47.0000] | 35.0000 [24.0000, 47.0000] |
| Unnecessary manoeuvres (at equal recall) | 63.0000 [48.0000, 78.0000] | 59.0000 [45.0000, 74.0250] |
| Unnecessary manoeuvre reduction (%) | — | 6.3492 [-14.4950, 23.0859] |
| F2 Score | 0.7391 [0.6815, 0.7944] | 0.7429 [0.6841, 0.7947] |
| PR-AUC | 0.6651 [0.5790, 0.7403] | 0.6953 [0.6206, 0.7627] |
| ROC-AUC (secondary) | 0.9445 [0.9212, 0.9644] | 0.9554 [0.9390, 0.9697] |
| Brier Score | 0.0571 [0.0485, 0.0664] | 0.0512 [0.0434, 0.0602] |
| Expected Calibration Error (ECE) | 0.0552 [0.0455, 0.0657] | 0.0517 [0.0427, 0.0614] |
| Final Log-Risk MSE (all) | 92.8847 [85.4685, 99.9987] | 35.8028 [32.9684, 38.9963] |
| Final Log-Risk MSE (dangerous) | 26.6430 [10.7466, 46.4067] | 100.4367 [85.6842, 116.2746] |

## 3. Conformal Intervals & Risk Control
- Split conformal coverage (all test): **0.9151** (mean width: 10.345 log10 units).
- Split conformal coverage (dangerous test events): **0.8600** (n=150).
- Conformal Risk Control / LTT guarantee: At 95% confidence under exchangeability of positives (n+=13), conditional missed-dangerous-event rate <= 0.25 at threshold p >= 0.0018.
- Caveat: conformal guarantees assume exchangeability; cross-mission / prevalence shifts make empirical coverage approximate.

## 4. Leave-One-Mission-Out (LOMO) Cross-Mission Generalization
- Missions evaluated: 12
- Mean PR-AUC: AEGIS **0.4701** vs Baseline A **0.4149**
- Mean MSE: AEGIS **39.2232** vs Baseline A **96.0965**

## 5. Value-of-Waiting Curve
|   cutoff_days | analysis_only   |   n_events |   n_positives |   aegis_pr_auc |   baseline_pr_auc |   aegis_expected_cost |   baseline_expected_cost |   aegis_recall |   baseline_recall |   aegis_unnecessary |   baseline_unnecessary |
|--------------:|:----------------|-----------:|--------------:|---------------:|------------------:|----------------------:|-------------------------:|---------------:|------------------:|--------------------:|-----------------------:|
|             6 | False           |       1619 |            96 |         0.3726 |            0.2837 |               0.01336 |                  0.01927 |         0.8333 |            0.7292 |                 201 |                    189 |
|             5 | False           |       1753 |           106 |         0.3966 |            0.3573 |               0.01631 |                  0.01553 |         0.783  |            0.7925 |                 196 |                    177 |
|             4 | False           |       1890 |           121 |         0.5029 |            0.4338 |               0.01582 |                  0.01842 |         0.7934 |            0.7521 |                 148 |                    149 |
|             3 | False           |       2045 |           138 |         0.6312 |            0.4876 |               0.01398 |                  0.01587 |         0.8261 |            0.7971 |                 115 |                    112 |
|             2 | False           |       2167 |           150 |         0.6953 |            0.6651 |               0.01485 |                  0.0178  |         0.8133 |            0.7667 |                  87 |                     63 |

## 6. Ablation Table
| variant                   |   pr_auc |   brier |     ece |   mse_all |   mse_dangerous |   unnecessary_at_base_recall |   f2_at_base_recall |
|:--------------------------|---------:|--------:|--------:|----------:|----------------:|-----------------------------:|--------------------:|
| full_aegis_default        |  0.69535 | 0.05124 | 0.05168 |   35.8028 |        100.437  |                           59 |              0.7429 |
| no_calibration_raw        |  0.69535 | 0.05067 | 0.05189 |   35.8028 |        100.437  |                           59 |              0.7429 |
| with_class_weight         |  0.44017 | 0.0609  | 0.05788 |   35.8028 |        100.437  |                          129 |              0.7418 |
| with_multi_cutoff_aug     |  0.62791 | 0.05494 | 0.05173 |   35.4659 |        104.865  |                           92 |              0.7125 |
| with_mission_id_ablation  |  0.6904  | 0.05086 | 0.05124 |   35.7646 |        100.258  |                           57 |              0.7448 |
| drop_physics              |  0.68672 | 0.05155 | 0.05183 |   35.868  |         99.6199 |                           59 |              0.7429 |
| drop_dynamics             |  0.68195 | 0.05156 | 0.05191 |   35.3482 |        101.421  |                           59 |              0.7429 |
| drop_uncertainty_collapse |  0.62894 | 0.05459 | 0.05323 |   36.6018 |         99.7862 |                           65 |              0.7372 |
| drop_od_quality           |  0.69339 | 0.05208 | 0.05259 |   36.7653 |        106.7    |                           67 |              0.7353 |

## 7. Failure-Case Gallery
| event_uid   | failure_type                         |   final_risk |   pred_final_risk |   last_risk_t2 |   calibrated_prob |   baseline_a_bin | reason                                                                              |
|:------------|:-------------------------------------|-------------:|------------------:|---------------:|------------------:|-----------------:|:------------------------------------------------------------------------------------|
| test_936    | False Negative / Underestimated Risk |       -4.639 |           -27.35  |        -18.916 |            0.0016 |                0 | Late risk spike after T-2d: pre-cutoff history stayed deeply low (no early signal). |
| test_1640   | False Negative / Underestimated Risk |       -4.116 |           -24.329 |        -23.016 |            0.0016 |                0 | Late risk spike after T-2d: pre-cutoff history stayed deeply low (no early signal). |
| test_709    | False Negative / Underestimated Risk |       -4.933 |           -17.319 |        -30     |            0.0016 |                0 | Late risk spike after T-2d: pre-cutoff history stayed deeply low (no early signal). |
| test_689    | False Negative / Underestimated Risk |       -5.368 |           -19.73  |        -30     |            0.0017 |                0 | Late risk spike after T-2d: pre-cutoff history stayed deeply low (no early signal). |
| test_1386   | False Positive / Late Decay          |       -6.915 |            -8.416 |         -4.687 |            0.4817 |                1 | Sustained high pre-cutoff risk (< -6) that partially decayed only inside T-2d.      |
| test_216    | False Positive / Late Decay          |       -7.626 |            -8.781 |         -5.305 |            0.3554 |                1 | Sustained high pre-cutoff risk (< -6) that partially decayed only inside T-2d.      |
| test_2067   | False Positive / Late Decay          |      -14.759 |           -11.774 |         -5.305 |            0.3305 |                1 | Sustained high pre-cutoff risk (< -6) that partially decayed only inside T-2d.      |
| test_409    | False Positive / Late Decay          |       -8.321 |           -15.16  |         -5.819 |            0.3058 |                1 | Sustained high pre-cutoff risk (< -6) that partially decayed only inside T-2d.      |
