"""NEW prospective pointwise five-fold Optuna search; not the historical study.
Uses a runtime-generated 778/86 outer split and a shared stratified fold assignment.
Does not access held-out test targets for tuning or claim to reproduce Table 8.
"""
import argparse,json
from pathlib import Path
import numpy as np
import optuna
from split_data import split_data, five_folds, DATA_PATH, DEFAULT_SPLIT_SEED
ROOT=Path(__file__).resolve().parent
import ppe_model_core as c

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trials',type=int,default=200)
    p.add_argument('--epochs',type=int,default=4000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--split-seed',type=int,default=DEFAULT_SPLIT_SEED)
    p.add_argument('--output',type=Path,default=ROOT/'outputs'/'new_pointwise_optuna')
    a=p.parse_args()
    if min(a.trials,a.epochs)<1: p.error('trials and epochs must be positive')
    data=c.read_inputs(DATA_PATH)
    dev,_=split_data(data,a.split_seed)
    folds=five_folds(dev,a.split_seed)
    if a.output.resolve()==(ROOT/'models').resolve() or (ROOT/'models').resolve() in a.output.resolve().parents: p.error('Do not overwrite supplied model artifacts')
    a.output.mkdir(parents=True,exist_ok=True)
    c.initialize_worker('ann')
    def objective(t):
        hp=dict(hidden=[t.suggest_int(f'n_units_{i}',32,256) for i in range(t.suggest_int('n_layers',2,8))],lr=t.suggest_float('lr',1e-5,1e-1,log=True),dropout=t.suggest_float('dropout',0.,0.2),batch_size=t.suggest_int('batch_size',16,64),activation=t.suggest_categorical('activation',['relu','gelu']),optimizer=t.suggest_categorical('optimizer',['adamw','adam','sgd']))
        losses=[]
        for i,(tr_idx,va_idx) in enumerate(folds):
            tr,va=dev.iloc[tr_idx],dev.iloc[va_idx]
            part=c.partition(tr,va,'ann')
            est,_=c.fit(part,'ann',hp,a.seed+i,a.epochs,validation_stop=True)
            pred=c.predict(est,'ann',part.y_scaler,part.x_eval)
            mse=float(np.mean((va['εs'].to_numpy()-pred)**2))
            if not np.isfinite(mse): raise optuna.TrialPruned('nonfinite validation MSE')
            losses.append(mse)
        t.set_user_attr('fold_mse',losses)
        return float(np.mean(losses))
    study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=a.seed))
    study.optimize(objective,n_trials=a.trials,catch=(FloatingPointError,))
    study.trials_dataframe().to_csv(a.output/'optuna_trials.csv',index=False)
    if not any(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials):
        raise RuntimeError('No completed Optuna trial; inspect optuna_trials.csv.')
    (a.output/'best_parameters.json').write_text(json.dumps({'note':'NEW prospective search; not historical','split_seed':a.split_seed,'mean_validation_mse':study.best_value,'parameters':study.best_params},indent=2))
    print(study.best_value)
if __name__=='__main__': main()
