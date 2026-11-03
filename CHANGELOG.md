# Changelog

## 0.2.1

- Added duplicate-aware holdout splitting using normalized comments as groups.
- Added stratified group cross-validation for model selection.
- Added dataset duplicate/conflicting-label audit information to training outputs.
- Evaluated the workflow on the supplied ParsOffensive workbook and documented
  the group-aware holdout results without redistributing the dataset.
- Added machine-readable real-data metrics and cross-validation results.

## 0.2.0

- Refactored the original training workflow into a reusable Python package.
- Preserved character-level TF-IDF, Logistic Regression, Random Forest, and
  Persian-aware text features.
- Added stratified cross-validation for model selection on training data only.
- Added a separate holdout evaluation, reusable inference, and model metadata.
- Added dataset validation, CLI commands, tests, linting, and GitHub Actions.
- Made plots optional and removed empty placeholder modules and unsupported
  economic-analysis claims.
