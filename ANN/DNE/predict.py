"""Inference with supplied or trusted locally trained weights; no held-out metrics."""
import argparse
from pathlib import Path
import pandas as pd
from split_data import ROOT,DATA_PATH
from model_core import read_data
from predict_models import predict
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-dir',type=Path,default=ROOT/'models')
    p.add_argument('--output',type=Path,default=ROOT/'outputs'/'predictions.csv')
    a=p.parse_args()
    d=read_data(DATA_PATH)
    y=predict('dne_ann',d,a.checkpoint_dir)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({'order':d.order,'observed':d['εs'],'predicted':y}).to_csv(a.output,index=False)
    print(f'Predicted {len(d)} rows. Mixed training/test data: no independent performance metric reported.')
if __name__=='__main__': main()
