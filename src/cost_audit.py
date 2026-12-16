"""Exploratory cross-fitted error calibration on V2 validation only."""
import csv
import hashlib
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from src.matched_review import DEST, ARMS, SEEDS, QUOTAS, TIE
from src.risk_policy import allocate, priority, NAMES
from src.score_review import outcomes

OUT = DEST.parent / "cost_v2"
RATIOS = (2, 5, 10, 20)


def folds(groups):
    ids = np.unique(groups)
    if len(ids) != 40:
        raise ValueError("Expected 40 validation scenes")
    for subset in np.random.default_rng(26411).permutation(ids).reshape(4, 10):
        yield np.isin(groups, subset)


def features(x):
    # Image evidence only. Compute ranks within each batch independently.
    score = priority(x)[0] / len(x)
    side = (x[:, 0] >= .5).astype(float)
    return np.column_stack((np.ones(len(x)), side, score, score * side))


def calibrate(a, errors, b, *, return_weights=False):
    def objective(w):
        z = a @ w
        penalty = w.copy()
        penalty[0] = 0
        loss = (np.logaddexp(0, z) - errors * z).sum() + .5 * penalty @ penalty
        return loss, a.T @ (expit(z) - errors) + penalty
    fit = minimize(objective, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x if return_weights else expit(b @ fit.x)


def review(x, p, ratio, quota, tie):
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or ratio <= 0:
        raise ValueError("Invalid probability or cost")
    mandatory = x[:, 1] < .5
    if not mandatory.sum() <= quota <= len(x):
        raise ValueError("Infeasible budget")
    loss = p * np.where(x[:, 0] < .5, ratio, 1)
    order = np.lexsort((tie, -loss, ~mandatory))
    mask = np.zeros(len(x), bool)
    mask[order[:quota]] = True
    return mask


def save(name, rows):
    with (OUT / name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=False)
    rows, diagnostics, summary = [], [], []
    for arm in ARMS:
        path = DEST / f"{arm}_policies.npz"
        with np.load(path) as data:
            meta, xs = data["meta"], data["x"]
            np.testing.assert_array_equal(data["seeds"], SEEDS)
        assert xs.shape == (5, 640, 4)
        y = meta[:, 4].astype(int)
        batches = list(folds(meta[:, 0]))
        assert all(i.sum() == 160 and y[i].sum() == 80 for i in batches)
        probs = np.full((5, 640), np.nan)
        for k, x in enumerate(xs):
            error = ((x[:, 0] >= .5) != y).astype(float)
            eligible = x[:, 1] >= .5
            design = np.empty((640, 4))
            for i in batches:
                design[i] = features(x[i])
            for fold, i in enumerate(batches):
                train = ~i & eligible
                p = calibrate(design[train], error[train], design[i])
                probs[k, i] = p
                keep = eligible[i]
                e = error[i][keep]
                diagnostics.append(dict(arm=arm, seed=SEEDS[k], fold=fold, n=len(e),
                    predicted=p[keep].mean(), observed=e.mean(), brier=np.mean((p[keep]-e)**2),
                    constant_brier=np.mean((error[train].mean()-e)**2)))
        np.savez_compressed(OUT / f"{arm}.npz", probabilities=probs, folds=batches,
                            seeds=SEEDS, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for quota in QUOTAS:
            for ratio in RATIOS:
                counts = np.zeros((5, len(NAMES)+2, 3), int)
                for k, x in enumerate(xs):
                    for i in batches:
                        d = allocate(x[i], quota//4, TIE[i])
                        cost = review(x[i], probs[k, i], ratio, quota//4, TIE[i])
                        # Rank passes first, breaking ties by image priority alone.
                        score = priority(x[i])[0]
                        fixed = review(x[i], 1-score/(2*len(score)+1), 2*len(score)+2,
                                       quota//4, TIE[i])
                        masks = np.vstack((d, cost, fixed))
                        assert np.all(masks.sum(1) == quota//4)
                        m, f = outcomes(x[i], y[i], masks)
                        slots = (masks & (x[i, 0] < .5)).sum(1)
                        counts[k] += np.column_stack((m, f, slots))
                for j, name in enumerate((*NAMES, "calibrated", "pass_first")):
                    tag = dict(arm=arm, quota=quota, ratio=ratio, policy=name)
                    for seed, (m, f, s) in zip(SEEDS, counts[:, j]):
                        rows.append(dict(**tag, seed=seed, misses=m, alarms=f, pass_slots=s,
                                         loss=ratio*m+f))
                    m, f, s = counts[:, j].mean(0)
                    summary.append(dict(**tag, misses=m, alarms=f, pass_slots=s, loss=ratio*m+f))
        print("Verified", arm, flush=True)
    save("per_seed.csv", rows)
    save("summary.csv", summary)
    save("calibration.csv", diagnostics)


if __name__ == "__main__":
    main()
