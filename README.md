# dinobyte (Deep learning Intelligence for Nuclear reactiOns Byte)

Deep learning toolkit for nuclear reactions, wrapping Keras 3 models together with
hyperparameter optimisation (KerasTuner), data handling and plotting helpers.

## Requirements

- Python >= 3.11
- TensorFlow / Keras 3 backend (GPU optional)

# Documentation

TODO: create automatic documentation and put link

# For developpers

## Installation

Install the package in editable mode together with the dev dependencies
(pytest, pytest-cov, ruff) needed to run the tests:

```
pip install -e ".[dev]"
```

Run the test suite:

```
pytest tests/
```

## Generate requirements.txt

Use the following command line to automatically generate the requirements:
```
pipreqs ${DINO}/src/ --savepath ${DINO}/requirements.txt --force
```
where `${DINO}` stands for the path to the working directory of this repo.
Note: `requirements.txt` mirrors the dependency floors declared in `pyproject.toml`.