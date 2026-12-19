"""Group-held-out synthetic classification; no real susceptibility predictions."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

BASE=Path(__file__).resolve().parents[1]
SEED=71
FEATURES=("slope_deg","rain_mm","ndvi","wetness")

def load(path: Path) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    """Load numeric features, labels and synthetic spatial group IDs."""
    with path.open(encoding="utf-8",newline="") as f: rows=list(csv.DictReader(f))
    if not rows: raise ValueError("Empty dataset")
    x=np.array([[float(r[k]) for k in FEATURES] for r in rows])
    y=np.array([int(r["label"]) for r in rows]); groups=np.array([int(r["group"]) for r in rows])
    if not np.isfinite(x).all() or set(y)!={0,1} or len(set(groups))<4: raise ValueError("Invalid sample")
    return x,y,groups

class TinyCNN:
    """Educational 1D convolution across feature order, not a spatial CNN."""
    def __init__(self,seed:int=SEED):
        self.rng=np.random.default_rng(seed); self.w=self.rng.normal(0,.15,(3,2)); self.b=np.zeros(3)
        self.v=self.rng.normal(0,.15,9); self.c=0.0
    def forward(self,x:np.ndarray)->tuple[np.ndarray,np.ndarray,np.ndarray]:
        windows=np.lib.stride_tricks.sliding_window_view(x,2,axis=1)
        z=windows@self.w.T+self.b; hidden=np.maximum(z,0)
        logits=hidden.reshape(len(x),-1)@self.v+self.c
        p=1/(1+np.exp(-np.clip(logits,-35,35)))
        return p,z,windows
    def fit(self,x:np.ndarray,y:np.ndarray,epochs:int=240,rate:float=.06)->"TinyCNN":
        for _ in range(epochs):
            p,z,windows=self.forward(x); hidden=np.maximum(z,0).reshape(len(x),-1)
            d=(p-y)/len(y); dv=hidden.T@d; dc=d.sum()
            dz=(d[:,None]*self.v[None,:]).reshape(z.shape)*(z>0)
            dw=np.einsum("ntf,ntk->fk",dz,windows); db=dz.sum(axis=(0,1))
            self.v-=rate*dv; self.c-=rate*dc; self.w-=rate*dw; self.b-=rate*db
        return self
    def predict_proba(self,x:np.ndarray)->np.ndarray:
        return self.forward(x)[0]

def evaluate(path:Path,use_xgboost:bool=False)->dict:
    """Hold out complete groups and fit preprocessing on training only."""
    x,y,g=load(path); train,test=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=SEED).split(x,y,g))
    if len(set(y[train]))<2 or len(set(y[test]))<2: raise ValueError("Both splits need two label classes")
    scaler=StandardScaler().fit(x[train]); a,b=scaler.transform(x[train]),scaler.transform(x[test])
    models={"random_forest":RandomForestClassifier(n_estimators=100,max_depth=5,random_state=SEED,n_jobs=1),
            "hist_gradient_boosting":HistGradientBoostingClassifier(max_iter=80,random_state=SEED)}
    if use_xgboost:
        from xgboost import XGBClassifier
        models["xgboost"]=XGBClassifier(n_estimators=80,max_depth=3,random_state=SEED,n_jobs=1)
    probabilities={k:m.fit(a,y[train]).predict_proba(b)[:,1] for k,m in models.items()}
    probabilities["educational_1d_cnn"]=TinyCNN().fit(a,y[train]).predict_proba(b)
    metrics={k:{"accuracy":float(accuracy_score(y[test],p>=.5)),"f1":float(f1_score(y[test],p>=.5,zero_division=0)),
                "roc_auc":float(roc_auc_score(y[test],p))} for k,p in probabilities.items()}
    return {"seed":SEED,"train_groups":sorted(set(g[train].tolist())),"test_groups":sorted(set(g[test].tolist())),
            "train_rows":len(train),"test_rows":len(test),"metrics":metrics,"data":"synthetic"}

def main()->None:
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,default=BASE/"data"/"synthetic.csv");p.add_argument("--xgboost",action="store_true")
    args=p.parse_args(); print(json.dumps(evaluate(args.input,args.xgboost),indent=2))
if __name__=="__main__": main()
