"""New, shared point-wise splits generated from the complete dataset at runtime.
No historical membership files are required or distributed. Not grouped validation.
"""
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parents[1] / 'Data Set' / 'CFB Data.csv'
DEFAULT_SPLIT_SEED = 42

def split_data(data, seed=DEFAULT_SPLIT_SEED):
    if len(data) != 864 or not data.order.is_unique:
        raise ValueError('Expected the complete 864-row dataset with unique observation IDs.')
    data = data.sort_values('order').reset_index(drop=True)
    # Round to the nearest integer to match the reported counts (778/86).
    dev, test = train_test_split(data, test_size=round(0.10*len(data)),
                                random_state=seed, stratify=data.Materials)
    dev = dev.reset_index(drop=True); test = test.reset_index(drop=True)
    assert len(dev) == 778 and len(test) == 86
    assert not set(dev.order) & set(test.order)
    assert set(dev.order) | set(test.order) == set(data.order)
    return dev, test

def five_folds(dev, seed=DEFAULT_SPLIT_SEED):
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(dev, dev.Materials))
    assert sorted(np.concatenate([va for _, va in folds]).tolist()) == list(range(len(dev)))
    return folds
