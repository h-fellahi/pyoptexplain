# Contributing

Version 0.1.0 of `pyoptexplain` was released.

## Development setup

```bash
python -m pip install -e ".[dev,cvxpy,pyomo,scip]"
```

Commercial backend tests additionally require the corresponding package and
solver license.

## Required checks

```bash
python -W error -m pytest
python -m pyflakes src
python -m build
python -m compileall src tests
python -m twine check dist/*
git diff --check
```

Add behavior-level tests for every new advertised capability. Keep optional
solver imports lazy. Do not add compatibility aliases for removed pre-release
APIs.
