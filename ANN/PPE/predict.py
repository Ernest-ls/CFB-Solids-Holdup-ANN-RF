"""Inference with supplied or trusted locally trained weights; no held-out metrics."""
import argparse
from pathlib import Path
import pandas as pd
from split_data import ROOT,DATA_PATH
import ppe_model_core as c
from predict_ppe import predict_frame
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-dir',type=Path,default=ROOT/'models'/'ann')
    p.add_argument('--output',type=Path,default=ROOT/'outputs'/'predictions.csv')
    a=p.parse_args()
    d=c.read_inputs(DATA_PATH)
    y=predict_frame('ann',a.checkpoint_dir,d)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({'order':d.order,'observed':d['εs'],'predicted':y}).to_csv(a.output,index=False)
    print(f'Predicted {len(d)} rows. Mixed training/test data: no independent performance metric reported.')
if __name__=='__main__': main()
