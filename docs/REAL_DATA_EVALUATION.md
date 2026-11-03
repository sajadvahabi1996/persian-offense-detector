# Real-dataset evaluation report

## Evaluation status

This report records one reproducible, group-aware evaluation run of version `0.2.1` on a locally supplied copy of the ParsOffensive dataset. The workbook itself is **not included** in this repository.

## Dataset and preprocessing

- Workbook: `ParsOffensive.xlsx`
- Worksheet: `ParsOffensive`
- Input columns: `comment`, `label`
- Original rows: **8,433**
- Original labels: **5,213 Neutral**, **3,220 Offensive**
- Rows retained after removing the one missing/empty comment: **8,432**
- Retained labels: **5,213 Neutral**, **3,219 Offensive**
- Unique normalized comments: **7,991**
- Repeated normalized-comment groups: **153**
- Redundant duplicate rows beyond one row per group: **441**
- Repeated normalized-comment groups with conflicting labels: **6 groups / 14 rows**

SHA-256 of the evaluated workbook:

```text
d5e6007ba4426b0f5e18b4c78e5156bbc2df782d0b756780ac63ef60748165c3
```

The dataset archive provided only a short title in its README and did not provide a complete annotation guideline, data provenance statement, or redistribution license. For that reason, neither the workbook nor individual comments are redistributed here. The hash identifies the exact workbook used for this run without publishing its contents.

## Evaluation protocol

1. Normalize Persian/Arabic character variants and whitespace using the package's `PersianNormalizer`.
2. Create a holdout split with `GroupShuffleSplit`, selecting the best of 128 candidate splits by test-size and class-prevalence proximity. The group key is the normalized comment.
3. Run five-fold `StratifiedGroupKFold` model selection on the training partition only. Exact normalized duplicates remain in the same fold.
4. Select the classifier by mean macro-F1 from training-only grouped cross-validation.
5. Fit the selected model on the full training partition and evaluate once on the untouched holdout partition.

The selected split contained **6,741 training rows** and **1,691 holdout rows**. It contained 6,392 unique normalized comments in training and 1,599 in holdout, with **zero normalized-comment overlap** between the two partitions.

This grouping step is important: a conventional row-level stratified split of this workbook placed 107 holdout rows whose normalized text also appeared in training. Group-aware splitting avoids this exact-duplicate leakage. It does not eliminate semantic or near-duplicate leakage.

## Model selection

| Candidate | Grouped CV macro-F1 (mean) | Standard deviation | Folds |
|---|---:|---:|---:|
| `LR_Text` | **0.8259** | 0.0101 | 5 |
| `LR_Combined` | 0.8175 | 0.0104 | 5 |
| `RF_Text` | 0.7001 | 0.0179 | 5 |

Selected model: **`LR_Text`** (character-level TF-IDF with Logistic Regression).

## Holdout results

| Metric | Result |
|---|---:|
| Accuracy | **0.8504** |
| Macro-F1 | **0.8333** |
| Offensive precision | 0.8907 |
| Offensive recall | 0.6935 |
| Offensive F1 | 0.7798 |
| ROC-AUC | 0.9093 |
| Average precision (PR-AUC summary) | 0.8930 |
| Brier score (lower is better) | 0.1138 |

Confusion matrix (rows = actual; columns = predicted; order = Neutral, Offensive):

|  | Predicted Neutral | Predicted Offensive |
|---|---:|---:|
| Actual Neutral | 990 | 55 |
| Actual Offensive | 198 | 448 |

The default decision threshold is `0.5`. At this threshold, the model has higher precision than recall for the Offensive class: it misses 198 of 646 offensive holdout examples. Threshold selection should be driven by the intended review workflow and evaluated on a separate validation set, not tuned against this holdout.

Machine-readable results are available in `real_data_holdout_metrics.json` and `real_data_cv_results.csv`.
The confusion matrix is shown below; additional ROC, precision-recall, and
calibration plots are stored in `figures/`.

![Confusion matrix](figures/confusion_matrix.png)

## Interpretation and limitations

- These figures describe one fixed, group-aware holdout from this workbook. They are not a guarantee of performance on other platforms, topics, time periods, dialects, or populations.
- Six repeated normalized-comment groups (14 rows) have conflicting labels. The original package does not provide enough annotation metadata to resolve those disagreements.
- The dataset is imbalanced, and offensive-class recall is materially lower than precision at the default threshold.
- The task is context-sensitive. Sarcasm, quotation, reclaimed language, target, conversation history, and annotator policy can change whether a comment is considered offensive.
- This model is a research/portfolio baseline. Do not use it as an autonomous moderation or punishment system. Human review, appeal, and context inspection are required.
- No claim is made that the predictions are fair, calibrated for deployment, or suitable for high-impact decisions.
- The dataset's provenance and redistribution rights were not established from the supplied archive. Do not add the workbook to the public repository unless those rights are confirmed.

## Reproduction

Install the project dependencies and place the authorized workbook at `data/ParsOffensive.xlsx`, then run:

```bash
python -m persian_offense_detector.cli train \
  --data data/ParsOffensive.xlsx \
  --output-dir artifacts \
  --plots
```

The training command records the split strategy, dataset audit, cross-validation scores, and holdout metrics. Plot generation requires the optional dependencies in `requirements-viz.txt`.
