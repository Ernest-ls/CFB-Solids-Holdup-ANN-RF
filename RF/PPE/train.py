"""Train PPE-RF on the complete dataset using a newly generated split.
Defaults use the supplied fixed hyperparameters, not a historical replay.
"""
import argparse,json
from pathlib import Path
from split_data import ROOT,DATA_PATH,split_data,DEFAULT_SPLIT_SEED
import ppe_model_core as c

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
    data=c.read_inputs(DATA_PATH)
    dev,test=split_data(data,a.split_seed)
    hp=json.loads((ROOT/'fixed_parameters.json').read_text())
    if a.params:
        search=json.loads(a.params.read_text())
        if search.get('split_seed')!=a.split_seed: p.error('Optuna and final training must use the same split seed')
        selected=search['parameters']
        if 'rf'=='ann':
            selected=dict(selected)
            layers=selected.pop('n_layers')
            selected['hidden']=[selected.pop(f'n_units_{i}') for i in range(layers)]
        hp.update(selected)
    c.initialize_worker('rf')
    part=c.partition(dev,test,'rf')
    est,log=c.fit(part,'rf',hp,a.seed,a.epochs)
    pred=c.predict(est,'rf',part.y_scaler,part.x_eval)
    metrics=c.score(part.y_eval,pred)
    a.output.mkdir(parents=True,exist_ok=True)
    import joblib
    joblib.dump({'estimator':est,'scaler':part.x_scaler,'features_in_order':c.FEATURES},a.output/'ppe_rf.joblib',compress=3)
    result={'note':'New point-wise split, not historical Table 7 evaluation','n_train':len(dev),'n_test':len(test),'split_seed':a.split_seed,'model_seed':a.seed,'metrics':metrics,'parameters':hp,'training':log}
    (a.output/'metrics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
