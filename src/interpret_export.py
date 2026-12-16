"""Local artifact for the two boosted classifiers and error-based review."""
import joblib
import sklearn
import numpy as np
from scipy.special import logit
from src.interpret_score import OUT, CORE, UNC, dataset, train


def infer(bundle,x):
    if x.shape[1]!=len(bundle["columns"]) or not np.isfinite(x).all():
        raise ValueError("Expected finite features in stored column order")
    predictions = {}
    for name in ("tree_basic","tree_uncertain"):
        model,scaler = bundle[name]
        p = model.predict_proba(x[:,:model.n_features_in_])[:,1]
        predictions[name] = scaler.predict_proba(logit(np.clip(p,1e-6,1-1e-6))[:,None])[:,1]
    p = predictions["tree_uncertain"]
    a = np.column_stack((abs(p-.5),p>=.5,x[:,len(CORE):]))
    predictions["error"] = bundle["review"].predict_proba(a)[:,1]
    return predictions


def main():
    x,y = dataset()
    bundle = dict(columns=CORE+UNC,sklearn=sklearn.__version__)
    p,e = train(x,y[:1280],bundle)
    path = OUT/"development.joblib"
    with path.open("xb") as f:
        joblib.dump(bundle,f)
    # Only load this freshly created, local model.
    replay = infer(joblib.load(path),x[1280:])
    with np.load(OUT/"predictions.npz") as z:
        for key,a in replay.items():
            np.testing.assert_allclose(a,z[key],atol=1e-12,rtol=0)
            print(key,len(a),"verified")


if __name__=="__main__":
    main()
