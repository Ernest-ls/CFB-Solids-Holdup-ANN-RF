# ANN and RF Models for Local Solids Holdup Prediction in a CFB Riser

This repository accompanies the manuscript *Machine-learning Characterization of Axial–radial Heterogeneity in Solids Holdup Across Particle Systems Within a Circulating Fluidized Bed Riser*.

## Environments

- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Optuna
- Joblib

The required package versions are specified in the `requirements.txt` file in each model directory.

## Introduction

This project establishes artificial neural network (ANN) and random forest (RF) models based on experimental data from a two-dimensional circulating fluidized bed (CFB) riser. Three particle representation strategies, namely diameter-based numerical encoding (DNE), physical property encoding (PPE), and one-hot encoding (OHE), are employed to investigate the influence of particle representation on local solids holdup prediction.

## Dataset

`Data Set/CFB Data.csv` contains 864 calibrated, time-averaged local solids holdup measurements before normalization, covering five particle systems and 16 particle-system–operating-condition combinations. The data were obtained from Xu, J. (2010), *Hydrodynamics Studies on Macro- and Micro-Flow Structure with Effects of Particle Properties in a Circulating Fluidized Bed*, Ph.D. dissertation, The University of Western Ontario, Canada.

## Repository Structure

```text
ANN/
├── DNE/
├── PPE/
└── OHE/
RF/
├── DNE/
├── PPE/
└── OHE/
Data Set/
└── CFB Data.csv
README.md
```

Each model directory includes training and prediction codes, an Optuna hyperparameter optimization script, trained models, and required dependencies.

## Code Files

- `train.py`: Training and testing of the corresponding model.
- `optuna_pointwise.py`: Optuna-based hyperparameter optimization.
- `predict.py`: Prediction using the provided trained model.
- `split_data.py`: Data partitioning for model training and evaluation.
- `model_core.py` / `ppe_model_core.py`: Feature construction and model implementation.
- `model_training.py`: ANN model training.
- `preprocessing.py`: Data preprocessing.
- `predict_models.py` / `predict_ppe.py`: Model prediction functions.
- `models/`: Representative trained models and corresponding configurations, including independently retrained models.
- `requirements.txt`: Required Python packages and dependencies.
