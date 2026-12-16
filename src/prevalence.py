"""Population sensitivity under class-prior shift on V2 validation."""
import csv
import hashlib
import numpy as np
from src.cost_audit import DEST, ARMS, SEEDS, QUOTAS, RATIOS, TIE, NAMES, folds
from src.cost_audit import OUT as COST, features, calibrate

OUT = DEST.parent / "prevalence_v2"
POLICIES = (*NAMES, "calibrated", "pass_first", "flag_first")
RATES = (1, 10, 50, 100, 250, 500)  # per thousand


def midrank(v, w):
    """Twice weighted midpoint rank, excluding the common additive constant."""
    _, idx = np.unique(v, return_inverse=True)
    mass = np.bincount(idx, weights=w).astype(np.int64)
    return (2 * mass.cumsum() - mass)[idx]


def scores(x, w):
    side = np.where(x[:, 0] >= .5, 1, -1)
    margin = midrank(abs(x[:, 0] - .5), w)
    image = margin + midrank(side*x[:, 2], w)
    combined = image + margin + midrank(side*x[:, 3], w)
    # Preserve original rank scale for the balanced calibration fit.
    s = image / (2*w.sum()) + 1/len(x)
    call = (side > 0).astype(float)
    return image, combined, np.column_stack((np.ones(len(x)), call, s, s*call))


def take(w, score, tie, budget):
    if not 0 <= budget <= w.sum():
        raise ValueError("Infeasible review budget")
    order = np.lexsort((tie, score))
    mass = w[order]
    result = np.zeros_like(w)
    result[order] = np.clip(budget - mass.cumsum() + mass, 0, mass)
    return result


def queues(w, clear, image, combined, tie, budget):
    result = [take(w, s, tie, budget) for s in (image, combined)]
    for alarm in (combined, image):
        for share in (3, 2, 1):
            slots = np.clip(budget*share//4, max(0, budget-w[~clear].sum()), w[clear].sum())
            result.append(take(w*clear, image, tie, slots)
                          + take(w*~clear, alarm, tie, budget-slots))
    result.append(take(w, image + (~clear)*(image.max()+1), tie, budget))
    result.append(take(w, combined + clear*(combined.max()+1), tie, budget))
    return np.stack(result)


def evaluate(x, y, batches):
    if (x[:, 1] < .5).any():
        raise ValueError("Study assumes no mandatory cases")
    design = np.empty((len(x), 4))
    for i in batches:
        design[i] = features(x[i])
    errors = ((x[:, 0] >= .5) != y).astype(float)
    counts = np.zeros((len(RATES), len(QUOTAS), len(RATIOS), len(POLICIES), 4))
    for i in batches:
        clear = x[i, 0] < .5
        truth = y[i]
        assert len(truth) == 160 and truth.sum() == 80
        variants = []
        for rate in RATES:
            w = np.where(truth, rate, 1000-rate)
            variants.append((w, *scores(x[i], w)))
        pred = calibrate(design[~i], errors[~i], np.vstack([v[-1] for v in variants]))
        for r, ((w, image, combined, _), p) in enumerate(zip(variants, pred.reshape(-1, 160))):
            for b, q in enumerate(QUOTAS):
                budget = w.sum()*q//640
                fixed = queues(w, clear, image, combined, TIE[i], budget)
                for c, ratio in enumerate(RATIOS):
                    sel = take(w, -p*np.where(clear, ratio, 1), TIE[i], budget)
                    d = np.vstack((fixed[:-2], sel, fixed[-2:]))
                    assert (d.sum(1) == budget).all() and ((d >= 0) & (d <= w)).all()
                    auto = w-d
                    counts[r,b,c] += np.column_stack((
                        auto @ (truth & clear), auto @ (~truth & ~clear),
                        auto @ (~truth & clear), d @ truth))
    return counts / 32  # four 80,000-unit populations to 10,000


def records(arm, counts):
    for (r,b,c,j), m in np.ndenumerate(counts[..., 0]):
        _, f, releases, reviewed = counts[r,b,c,j]
        yield dict(arm=arm, prevalence=RATES[r]/1000, quota=QUOTAS[b], ratio=RATIOS[c],
                   policy=POLICIES[j], misses=m, alarms=f, correct_releases=releases,
                   reviewed_defects=reviewed, miss_fraction=m/(10*RATES[r]),
                   defect_fraction_released=m/(m+releases) if m+releases else None,
                   loss=m*RATIOS[c]+f)


def save(name, rows):
    with (OUT/name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=False)
    with (COST/"per_seed.csv").open() as f:
        ref = {(a["arm"], int(a["seed"]), int(a["quota"]), int(a["ratio"]), a["policy"]):
               (int(a["misses"]), int(a["alarms"])) for a in csv.DictReader(f)}
    rows, summary = [], []
    for arm in ARMS:
        path = DEST/f"{arm}_policies.npz"
        with np.load(path) as z, np.load(COST/f"{arm}.npz") as prior:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == prior["sha256"].item()
            np.testing.assert_array_equal(z["seeds"], SEEDS)
            meta, xs = z["meta"], z["x"]
            batches = list(folds(meta[:, 0]))
            np.testing.assert_array_equal(batches, prior["folds"])
        results = []
        for seed, x in zip(SEEDS, xs):
            counts = evaluate(x, meta[:, 4].astype(bool), batches)
            results.append(counts)
            for a in records(arm, counts):
                if a["prevalence"] == .5 and a["policy"] != "flag_first":
                    key = (arm, seed, a["quota"], a["ratio"], a["policy"])
                    np.testing.assert_allclose(np.array([a["misses"], a["alarms"]])*.064, ref.pop(key))
                rows.append(dict(seed=seed, **a))
        summary.extend(records(arm, np.mean(results, axis=0)))
    assert not ref
    save("per_seed.csv", rows)
    save("summary.csv", summary)


if __name__ == "__main__":
    main()
