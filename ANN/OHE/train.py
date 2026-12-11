"""Train OHE-ANN on the complete dataset using a newly generated split.
Defaults use the supplied fixed hyperparameters, not a historical replay.
"""
import argparse,json
from pathlib import Path
from split_data import ROOT,DATA_PATH,split_data,DEFAULT_SPLIT_SEED
from model_core import read_data, ANN_PARAMS, RF_PARAMS, metrics as score
from model_training import train_ann_predict
from preprocessing import serialize_scaler

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=500,help='ANN maximum epochs; ignored for RF')
    p.add_argument('--seed',type=int,default=42,help='Model training seed')
    p.add_argument('--split-seed',type=int,default=DEFAULT_SPLIT_SEED)
    p.add_argument('--output',type=Path,default=ROOT/'outputs'/'retrained')
    p.add_argument('--params',type=Path,help='Optional best_parameters.json produced by optuna_pointwise_new.py')
    a=p.parse_args()
    if a.epochs<1: p.error('epochs must be positive')
    if a.output.resolve()==(ROOT/'models').resolve() or (ROOT/'models').resolve() in a.output.resolve().parents: p.error('Do not overwrite supplied model artifacts')
    data=read_data(DATA_PATH)
    dev,test=split_data(data,a.split_seed)
    hp=dict(ANN_PARAMS['ohe_reduced'])
    if a.params:
        search=json.loads(a.params.read_text())
        if search.get('split_seed')!=a.split_seed: p.error('Optuna and final training must use the same split seed')
        selected=search['parameters']
        if 'ann'=='ann':
            selected=dict(selected)
            layers=selected.pop('n_layers')
            selected['hidden']=[selected.pop(f'n_units_{i}') for i in range(layers)]
        hp.update(selected)
    pred,est,sx,sy,log=train_ann_predict(dev,test,'ohe_reduced',params=hp,epochs=a.epochs,seed=a.seed)
    metrics=score(test['εs'],pred)
    a.output.mkdir(parents=True,exist_ok=True)
    import torch
    torch.save(est.state_dict(),a.output/'ohe_ann_state_dict.pt')
    (a.output/'ohe_ann_preprocessing.json').write_text(json.dumps({'model_name':'ohe_ann','encoding':'ohe_reduced','feature_columns':list(sx.feature_names_in_),'input_scaler':serialize_scaler(sx),'target_scaler':serialize_scaler(sy),'ann_hyperparameters':hp,'seed':a.seed,'notes':'New training on a runtime-generated split, not the supplied historical checkpoint.'},indent=2))
    result={'note':'New point-wise split, not historical Table 7 evaluation','n_train':len(dev),'n_test':len(test),'split_seed':a.split_seed,'model_seed':a.seed,'metrics':metrics,'parameters':hp,'training':log}
    (a.output/'metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
