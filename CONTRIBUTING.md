# Contributing

1. Create a branch from `main`.
2. Install development dependencies: `python -m pip install -e ".[dev]"`.
3. Run tests: `python -m pytest -v`.
4. Run lint: `ruff check src scripts tests`.
5. Never commit private datasets, trained models, or personal data.
6. Document changes to text normalization, label mapping, training, or metrics.
7. Do not claim model performance without naming the dataset and split method.

Pull requests should include context, implementation details, test results,
and any expected impact on model behavior.
