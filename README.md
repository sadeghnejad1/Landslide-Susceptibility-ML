# Landslide Susceptibility ML

[![Python checks](https://github.com/sadeghnejad1/Landslide-Susceptibility-ML/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sadeghnejad1/Landslide-Susceptibility-ML/actions/workflows/ci.yml) [![Releases](https://img.shields.io/github/v/release/sadeghnejad1/Landslide-Susceptibility-ML)](https://github.com/sadeghnejad1/Landslide-Susceptibility-ML/releases)

A reproducible, **synthetic** classification demonstration of Random Forest, histogram gradient boosting and a small educational 1D convolutional neural network.

## Example output

![Actual demonstration output from the bundled synthetic sample](docs/demo.svg)


## Dataset and experiment

`data/synthetic.csv` contains 288 artificial records across 12 synthetic group IDs, generated from a seeded probabilistic rule (seed 71). Fields: group ID, slope (degrees), rain (mm), NDVI (unitless), wetness fraction, binary label. Groups are not actual places.

• Entire groups are held out using GroupShuffleSplit (25% of groups). No feature preprocessing is fit on held-out observations.
• Metrics: accuracy, F1 and ROC-AUC; threshold 0.5 for binary predictions.
• CNN uses shared two-feature windows across the four ordered variables, with a ReLU layer and sigmoid probability. The feature ordering is illustrative, not a physically justified spatial or temporal convolution.
• HistGradientBoosting is a scikit-learn baseline, **not XGBoost**.

Optional XGBoost example: `python -m pip install -r requirements-xgboost.txt` then `python -m src.demo --xgboost`. The dedicated CI job installs the pinned XGBoost dependency and checks grouped holdout, repeatability, finite probabilities, model serialization and invalid data. See the linked workflow for its current status.

Regenerate the exact artificial sample with `python -m src.generate_sample`.

## Limitations

Results are artifacts of simulated labels and must never be presented as observed landslide model performance. Group holdout is a teaching analogue for spatial holdout, not true geographic validation. No model persistence, uncertainty calibration or hazard predictions are provided.

## Quick start

Python 3.12 is the tested runtime. From this repository directory:

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\activate` (Windows CMD) or `source .venv/bin/activate` (macOS/Linux), then:

```bash
python -m pip install -r requirements.txt
python -m src.demo
python -m unittest discover -s tests -v
```

The demonstration works without accounts, credentials or external data services. The workflow under `.github/workflows/ci.yml` repeats the compile, unit-test and CLI checks on GitHub.

## Data and responsible use

See [DATA.md](DATA.md). Bundled data is synthetic and generated for illustration, not field measurements, and contains no private research files. Do not commit credentials or restricted data. There is no claim of operational hazard prediction, validated scientific performance, or reproduction of the author's published findings.

## About

Mostafa Sadeghnejad, Ph.D. | GeoAI and geospatial data science

[MikeGeoAI](https://mikegeoai.com/) · [Research Lab](https://mikegeoai.com/lab.html) · [GitHub profile](https://github.com/sadeghnejad1)
