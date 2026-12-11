#!/usr/bin/env python3
"""Prediction helper for trusted trained models; use predict.py as the command-line entry point."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent

from model_core import FEATURES,build_ann,metrics
from preprocessing import transform_with_saved_scaler,inverse_transform_with_saved_scaler

def predict(name,df,ckpt_dir):
    name=str(name);ckpt_dir=Path(ckpt_dir)
    if name not in {'dne_ann','ohe_ann','dne_rf','ohe_rf'}:raise ValueError('Unknown model name')
    enc='dne' if name.startswith('dne') else 'ohe_reduced'
    columns=FEATURES[enc]
    absent=[c for c in columns if c not in df]
    if absent:raise ValueError(f'Missing features: {absent}')
    x=df[columns].to_numpy(dtype=float)
    if name.endswith('_rf'):
        import joblib
        # joblib is pickle-based: never load models from untrusted sources.
        bundle=joblib.load(ckpt_dir/f'{name}.joblib')
        y=bundle['estimator'].predict(bundle['scaler'].transform(pd.DataFrame(x,columns=columns)))
    else:
        import torch
        data=json.loads((ckpt_dir/f'{name}_preprocessing.json').read_text(encoding='utf-8'))
        if data['feature_columns']!=columns:raise ValueError('Feature order differs from saved training configuration')
        hp=data['ann_hyperparameters']
        model=build_ann(enc,hp['hidden'],hp['dropout'],hp['activation'])
        model.load_state_dict(torch.load(ckpt_dir/f'{name}_state_dict.pt',map_location='cpu',weights_only=True))
        model.eval()
        xx=transform_with_saved_scaler(x,data['input_scaler'])
        with torch.no_grad():y_scaled=model(torch.tensor(xx,dtype=torch.float32)).numpy()
        y=inverse_transform_with_saved_scaler(y_scaled,data['target_scaler']).ravel()
    return np.asarray(y).ravel()

