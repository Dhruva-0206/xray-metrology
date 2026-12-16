"""Scene-held-out specificity audit of initial CNN 1 connectivity decisions."""
import csv
import hashlib
import numpy as np
from src.cost_audit import DEST, ARMS, SEEDS, folds
from src.prevalence import RATES

OUT = DEST.parent / "specificity_v2"
CUTS = np.arange(61)/100
LIMITS = ("baseline", 10, 20)


def choose(score, y, limit):
    """Minimize alarms subject to a fit-only miss cap. Never relax the cap."""
    pos, neg = score[y], score[~y]
    if not len(pos) or not len(neg):
        raise ValueError("Both classes required")
    cap = (pos < .5).sum() if limit == "baseline" else len(pos)*limit//100
    misses = (pos[:, None] < CUTS).sum(0)
    alarms = (neg[:, None] >= CUTS).sum(0)
    ok = np.flatnonzero(misses <= cap)
    if not len(ok):
        return None, int(cap), int(misses[0]), int(alarms[0])
    j = min(ok, key=lambda k: (alarms[k], misses[k], abs(k-50), k))
    return CUTS[j], int(cap), int(misses[j]), int(alarms[j])


def crossfit(score, y, groups, views, limit, by_view):
    selected = np.full(len(score), np.nan)
    log = []
    for fold, held in enumerate(folds(groups)):
        for v in np.unique(views) if by_view else [None]:
            subset = views == v if v is not None else np.ones_like(held)
            fit, check = subset & ~held, subset & held
            t, cap, m, a = choose(score[fit], y[fit], limit)
            if t is None:
                log.append(dict(fold=fold, views=v, cutoff=None, fit_cap=cap, fit_misses=m,
                                fit_alarms=a, held_misses=None, held_alarms=None))
                continue
            selected[check] = t
            log.append(dict(fold=fold, views=v, cutoff=t, fit_cap=cap, fit_misses=m,
                            fit_alarms=a, held_misses=int((score[check & y] < t).sum()),
                            held_alarms=int((score[check & ~y] >= t).sum())))
    if not np.isfinite(selected).all():
        return None, log
    return score >= selected, log


def metrics(sens, spec, rate):
    tp, fp = rate*sens, (1-rate)*(1-spec)
    return dict(prevalence=rate, misses=10000*rate*(1-sens), alarms=10000*fp,
                precision=tp/(tp+fp) if tp+fp else None)


def save(name, rows):
    with (OUT/name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for arm in ARMS:
        data = [r for r in curves if r["arm"] == arm and r["prevalence"] == .01]
        x = [r["sensitivity"] for r in data]
        for ax, key in zip(axes, ("specificity", "precision")):
            line, = ax.plot(x, [r[key] for r in data], label=arm)
            ax.scatter(x[50], data[50][key], color=line.get_color(), zorder=3)
    for ax, label in zip(axes, ("Specificity", "Precision at 1% prevalence")):
        ax.set(xlabel="Sensitivity (recall)", ylabel=label)
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle("Initial calls across cutoffs 0.00–0.60   •   dots mark 0.50")
    fig.savefig(OUT/"curves.png", dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=False)
    logs, seeds, summary, curves = [], [], [], []
    for arm in ARMS:
        path = DEST/f"{arm}_policies.npz"
        with np.load(path) as z:
            meta, x = z["meta"], z["x"]
            np.testing.assert_array_equal(z["seeds"], SEEDS)
        assert x.shape == (5, 640, 4) and np.isfinite(x).all()
        if (x[:, :, 1] < CUTS.max()).any():
            raise ValueError("Missing centers require a separate review protocol")
        y = meta[:, 4].astype(bool)
        assert y.sum() == 320
        scores = x[:, :, 0]
        for t in CUTS:
            sens = (scores[:, y] >= t).mean()
            spec = (scores[:, ~y] < t).mean()
            for r in RATES:
                curves.append(dict(arm=arm, cutoff=t, sensitivity=sens, specificity=spec,
                                   **metrics(sens, spec, r/1000)))
        predictions = {"fixed": scores >= .5}
        for limit in LIMITS:
            for by_view in (False, True):
                name = ("views_" if by_view else "global_") + str(limit)
                calls = []
                for seed, score in zip(SEEDS, scores):
                    call, log = crossfit(score, y, meta[:, 0], meta[:, 1], limit, by_view)
                    calls.append(call)
                    logs.extend(dict(arm=arm, policy=name, seed=seed, **row) for row in log)
                if all(call is not None for call in calls):
                    predictions[name] = np.stack(calls)
        np.savez_compressed(OUT/f"{arm}.npz", sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            meta=meta, seeds=SEEDS, **predictions)
        for name, calls in predictions.items():
            m = (~calls[:, y]).sum(1)
            a = calls[:, ~y].sum(1)
            for k, seed in enumerate(SEEDS):
                seeds.append(dict(arm=arm, policy=name, seed=seed, misses=m[k], alarms=a[k]))
            sens, spec = 1-m.mean()/320, 1-a.mean()/320
            for r in RATES:
                summary.append(dict(arm=arm, policy=name, sensitivity=sens, specificity=spec,
                                    **metrics(sens, spec, r/1000)))
    save("cutoffs.csv", logs)
    save("per_seed.csv", seeds)
    save("summary.csv", summary)
    save("curves.csv", curves)
    plot(curves)


if __name__ == "__main__":
    main()
