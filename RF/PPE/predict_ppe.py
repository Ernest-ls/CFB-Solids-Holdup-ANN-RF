#!/usr/bin/env python3
"""Predict solids holdup from raw, unscaled columns in the PPE feature schema."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ppe_model_core import ROOT, FEATURES, network, verify


def predict_frame(model, directory, frame):
    missing = set(FEATURES) - set(frame.columns)
    verify(not missing, f"Required PPE input columns are missing: {sorted(missing)}")
    x = frame[list(FEATURES)].to_numpy(float)
    verify(np.isfinite(x).all(), "PPE inputs contain a missing or nonfinite value.")
    if model == "rf":
        # The RF pickle must come from this package or another trusted run.
        bundle = joblib.load(directory / "ppe_rf.joblib")
        verify(tuple(bundle["features_in_order"]) == FEATURES, "RF schema mismatch.")
        return bundle["estimator"].predict(bundle["scaler"].transform(x))

    import torch

    torch.set_num_threads(1)
    preprocessing = json.loads((directory / "ppe_ann_preprocessing.json").read_text())
    verify(tuple(preprocessing["features_in_order"]) == FEATURES, "ANN schema mismatch.")
    model_net = network(preprocessing["model_parameters"])
    model_net.load_state_dict(torch.load(directory / "ppe_ann_state_dict.pt",
                                         map_location="cpu", weights_only=True))
    model_net.eval()
    sx, sy = preprocessing["x"], preprocessing["y"]
    scaled_inputs = x * np.array(sx["scale_"]) + np.array(sx["min_"])
    with torch.inference_mode():
        pred_scaled = model_net(torch.tensor(scaled_inputs, dtype=torch.float32)).numpy().astype(float)
    return ((pred_scaled - np.array(sy["min_"])) / np.array(sy["scale_"])).ravel()


