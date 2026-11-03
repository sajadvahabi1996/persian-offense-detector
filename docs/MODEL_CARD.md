# Model card

## Summary

A scikit-learn baseline for classifying Persian comments as `Neutral` or
`Offensive`. The current candidate set uses character-level TF-IDF with
Logistic Regression, character-level TF-IDF with Random Forest, and a
TF-IDF-plus-text-feature Logistic Regression pipeline.

## Intended use

Research, portfolio demonstration, and decision support for human review of
Persian-language comments. Predictions can help prioritize items for review,
but must not independently determine sanctions, bans, or other adverse actions.

## Out-of-scope use

- Autonomous content moderation or user punishment.
- High-impact decisions without human review and appeal.
- Claims of universal performance across Persian dialects, domains, platforms,
  time periods, or conversational contexts.

## Data

The workflow expects an Excel workbook with `comment` and `label` columns.
Labels are mapped as `Neutral = 0` and `Offensive = 1`. The evaluated
ParsOffensive workbook is not included in this repository. Its source archive
did not provide a complete annotation guideline, provenance statement, or
redistribution license.

## Model approach

- Persian/Arabic character normalization and whitespace normalization.
- Character-level TF-IDF with `char_wb` n-grams of length 2–6.
- Candidate models: `LR_Text`, `LR_Combined`, and `RF_Text`.
- Exact normalized comments are grouped together in the holdout split and in
  five-fold `StratifiedGroupKFold` model selection to reduce exact-duplicate
  leakage.
- Candidate selection uses mean macro-F1 on the training partition only.
- The selected model is evaluated once on a separate holdout partition.

## Evaluation on the supplied dataset

One group-aware run on 8,432 usable rows selected `LR_Text`. Holdout results:

- Accuracy: **0.8504**
- Macro-F1: **0.8333**
- Offensive precision: **0.8907**
- Offensive recall: **0.6935**
- Offensive F1: **0.7798**
- ROC-AUC: **0.9093**
- Average precision: **0.8930**

The test set contained 1,691 rows and had zero overlap of normalized exact
comments with the training set. Full protocol, data audit, confusion matrix,
and limitations are documented in
[`REAL_DATA_EVALUATION.md`](REAL_DATA_EVALUATION.md).

## Limitations and risks

- Six repeated normalized-comment groups (14 rows) in the supplied workbook
  have conflicting labels.
- Offensive-class recall is lower than precision at the default 0.5 threshold;
  198 of 646 Offensive holdout rows were missed in this run.
- Offensive language is context-dependent. Quotation, sarcasm, reclaimed
  language, target, and conversation history can change interpretation.
- Label definitions and annotator agreement affect measured performance.
- Near-duplicate or semantically similar text can still occur across splits;
  grouping only prevents exact normalized-comment overlap.
- Probability estimates are not established as calibrated for deployment.

## Ethical and operational guidance

Use human review, context inspection, and an appeal process. Monitor false
positives and false negatives separately. Do not treat the model's output as a
finding of intent, identity, or harmfulness.
