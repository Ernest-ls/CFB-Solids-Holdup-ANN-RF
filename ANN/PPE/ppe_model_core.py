"""Fixed-configuration PPE training and verification helpers."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent
CV_PATIENCE = 30
REFIT_PATIENCE = 100
FEATURES = ("dp_um", "rho_p_kg_m3", "phi", "rho_bulk_kg_m3", "LP", "H", "Ug", "Gs")
TARGET = "εs"
METRICS = ("MSE", "RMSE", "MAE", "R2", "SMAPE_percent")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def score(observed, predicted):
    observed = np.asarray(observed, dtype=float).ravel()
    predicted = np.asarray(predicted, dtype=float).ravel()
    verify(len(observed) == len(predicted) and len(observed) > 1, "Invalid score input sizes.")
    verify(np.isfinite(predicted).all(), "Nonfinite model predictions.")
    residual = predicted - observed
    mse = float(np.mean(residual ** 2))
    denominator = np.abs(observed) + np.abs(predicted)
    smape = np.divide(2 * np.abs(residual), denominator,
                      out=np.zeros_like(denominator), where=denominator != 0)
    r2 = 1 - np.sum(residual ** 2) / np.sum((observed - observed.mean()) ** 2)
    return dict(MSE=mse, RMSE=float(np.sqrt(mse)), MAE=float(np.abs(residual).mean()),
                R2=float(r2), SMAPE_percent=float(smape.mean() * 100))


# Static material descriptors transcribed from the supplied Table 2 lookup.
# Sand sphericity is the midpoint of the reported range, (0.554 + 0.628)/2.
PARTICLE_PROPERTIES = [{'Materials': 0, 'particle': 'FCC', 'dp_um': 67, 'rho_p_kg_m3': 1877, 'phi': 0.95, 'rho_bulk_kg_m3': 1125}, {'Materials': 1, 'particle': 'Glassbead 1', 'dp_um': 76, 'rho_p_kg_m3': 2453, 'phi': 1.0, 'rho_bulk_kg_m3': 1434}, {'Materials': 2, 'particle': 'Glassbead 2', 'dp_um': 134, 'rho_p_kg_m3': 2403, 'phi': 1.0, 'rho_bulk_kg_m3': 1421}, {'Materials': 3, 'particle': 'Glassbead 3', 'dp_um': 288, 'rho_p_kg_m3': 2498, 'phi': 1.0, 'rho_bulk_kg_m3': 1475}, {'Materials': 4, 'particle': 'Sand', 'dp_um': 138, 'rho_p_kg_m3': 2467, 'phi': 0.591, 'rho_bulk_kg_m3': 1453}]


def read_inputs(data_path):
    data = pd.read_csv(data_path)
    if TARGET not in data.columns and 'S' in data.columns:
        data = data.rename(columns={'S': TARGET})
    props = pd.DataFrame(PARTICLE_PROPERTIES)
    verify(data["order"].tolist() == list(range(1, 865)), "Unexpected sequence of observation IDs.")
    verify(set(data.Materials) == set(props.Materials) == set(range(5)), "Unexpected particle systems.")
    verify(not data[["SMD", "LP", "H", "Ug", "Gs", TARGET]].isna().any().any(),
           "Missing experimental values.")
    verify(data[TARGET].between(0, 1).all(), "Observed holdup outside the physical range.")
    verify((data.groupby(["Materials", "Ug", "Gs"]).size() == 54).all() and
           data.groupby(["Materials", "Ug", "Gs"]).ngroups == 16 and
           not data.duplicated(["Materials", "Ug", "Gs", "H", "LP"]).any() and
           data.H.nunique() == 6 and data.LP.nunique() == 9, "Unexpected condition/grid structure.")
    data = data.merge(props, on="Materials", how="left", validate="many_to_one", sort=False)
    verify(np.isfinite(data[list(FEATURES)].to_numpy()).all(), "Invalid PPE feature values.")
    verify(np.array_equal(data.SMD, data.dp_um), "Table 2 diameter mismatches.")
    verify(np.isclose(props.loc[props.Materials.eq(4), "phi"].item(), (0.554 + 0.628) / 2),
           "Sand sphericity must be the Table 2 range midpoint.")
    return data



@dataclass
class Partition:
    x: np.ndarray
    y: np.ndarray
    x_eval: np.ndarray
    y_eval: np.ndarray
    x_scaler: MinMaxScaler
    y_scaler: MinMaxScaler | None


def partition(train, evaluate, model):
    xt = train[list(FEATURES)].to_numpy(float)
    xv = evaluate[list(FEATURES)].to_numpy(float)
    yt = train[TARGET].to_numpy(float)
    yv = evaluate[TARGET].to_numpy(float)
    sx = MinMaxScaler().fit(xt)
    sy = MinMaxScaler().fit(yt[:, None]) if model == "ann" else None
    np.testing.assert_array_equal(sx.data_min_, xt.min(axis=0))
    np.testing.assert_array_equal(sx.data_max_, xt.max(axis=0))
    verify(sx.n_samples_seen_ == len(train), "Feature scaler fit count differs from training count.")
    if sy is not None:
        np.testing.assert_array_equal(sy.data_min_, [yt.min()])
        np.testing.assert_array_equal(sy.data_max_, [yt.max()])
        verify(sy.n_samples_seen_ == len(train), "Target scaler fit count differs from training count.")
    return Partition(sx.transform(xt), yt, sx.transform(xv), yv, sx, sy)


def network(params):
    from torch import nn

    activation = {"relu": nn.ReLU, "gelu": nn.GELU}[params["activation"]]
    layers = []
    n_in = len(FEATURES)
    for i, n_out in enumerate(params["hidden"]):
        layers.extend([nn.Linear(n_in, n_out), activation()])
        if i < len(params["hidden"]) - 1:
            layers.append(nn.Dropout(params["dropout"]))
        n_in = n_out
    layers.append(nn.Linear(n_in, 1))
    return nn.Sequential(*layers)


def fit_ann(data, params, seed, epochs, validation_stop):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    net = network(params)
    for layer in net.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
    name = params["optimizer"]
    lr = params["lr"]
    optimizers = {"adamw": (torch.optim.AdamW, {"weight_decay": 0.01}),
                  "adam": (torch.optim.Adam, {}),
                  "sgd": (torch.optim.SGD, {"momentum": 0.9})}
    optimizer, kwargs = optimizers[name]
    optimizer = optimizer(net.parameters(), lr=lr, **kwargs)
    x = torch.tensor(data.x, dtype=torch.float32)
    y = torch.tensor(data.y_scaler.transform(data.y[:, None]).ravel(), dtype=torch.float32)
    if validation_stop:
        x_val = torch.tensor(data.x_eval, dtype=torch.float32)
        y_val = torch.tensor(data.y_scaler.transform(data.y_eval[:, None]).ravel(), dtype=torch.float32)
    patience = CV_PATIENCE if validation_stop else REFIT_PATIENCE
    loader = DataLoader(TensorDataset(x, y), batch_size=params["batch_size"], shuffle=True)
    best = float("inf")
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        net.train()
        total = 0.0
        for x_batch, y_batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(net(x_batch).squeeze(-1), y_batch)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x_batch)
        train_mse = total / len(x)
        monitor = train_mse
        if validation_stop:
            net.eval()
            with torch.no_grad():
                monitor = nn.functional.mse_loss(net(x_val).squeeze(-1), y_val).item()
        if not np.isfinite(train_mse) or not np.isfinite(monitor):
            raise FloatingPointError(f"ANN diverged at epoch {epoch}.")
        if monitor < best:
            best = monitor
            best_epoch = epoch
        if epoch - best_epoch >= patience:
            break
    net.eval()
    return net, dict(epochs_completed=epoch, best_monitored_epoch=best_epoch,
                     best_monitored_scaled_mse=best, last_monitored_scaled_mse=monitor,
                     early_stopping_monitor="validation_mse" if validation_stop else "training_mse", seed=seed)


def fit(data, model, params, seed, epochs, validation_stop=False):
    if model == "ann":
        return fit_ann(data, params, seed, epochs, validation_stop)
    estimator = RandomForestRegressor(**params, random_state=seed, n_jobs=1)
    return estimator.fit(data.x, data.y), {"seed": seed}


def predict(estimator, model, y_scaler, x):
    if model == "rf":
        return estimator.predict(x)
    import torch

    with torch.inference_mode():
        predicted = estimator(torch.tensor(x, dtype=torch.float32)).numpy().astype(float)
    return y_scaler.inverse_transform(predicted).ravel()


def initialize_worker(model):
    if model == "ann":
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)


def evaluate_fold(task):
    data, model, params, seed, epochs = task
    try:
        estimator, training = fit(data, model, params, seed, epochs, validation_stop=True)
        pred = predict(estimator, model, data.y_scaler, data.x_eval)
        return score(data.y_eval, pred), training, pred
    except (FloatingPointError, ValueError) as error:
        if model == "ann" and ("nonfinite" in str(error).lower() or
                               isinstance(error, FloatingPointError)):
            return None, {"error": str(error), "seed": seed}, None
        raise


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
