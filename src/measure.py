"""V1 horizontal clearance. Edge coordinates use integer pixel centers."""
import numpy as np
from scipy.ndimage import label
from scipy.special import ndtr

METHODS = ("integer", "linear", "gradient", "profile")
# A falling edge, with interior at sample 0 and exterior at 1.
OFFSETS = np.arange(-1, 3)
SHIFTS = np.arange(101) / 100
TEMPLATES = ndtr((SHIFTS[None, :, None]-OFFSETS) /
                 np.array([.25, .45, .7, 1., 1.4])[:, None, None]).reshape(-1, 4)


def offsets(p):
    linear = (p[:, 1]-.5)/(p[:, 1]-p[:, 2])
    slopes = np.maximum(-np.diff(p, axis=1), 0)
    gradient = (slopes * [-.5, .5, 1.5]).sum(1)/slopes.sum(1)
    # Least-squares fit to a unit-contrast Gaussian-blurred step.
    cost = ((p[:, None, :]-TEMPLATES)**2).sum(2)
    profile = SHIFTS[cost.argmin(1) % len(SHIFTS)]
    return np.stack([np.full(len(p), .5), linear, gradient, profile])


def measure(image):
    a = np.asarray(image, dtype=float)
    if a.shape != (128,128) or not np.isfinite(a).all():
        raise ValueError("Expected a finite 128 by 128 image")
    labels, _ = label(a >= .5, structure=np.ones((3,3)))
    left, right = labels[64,[42,86]]
    if not left or not right:
        return {}, "missing"
    if left == right:
        return {}, "merged"
    rows = np.arange(54,75)
    l, r = labels[rows] == left, labels[rows] == right
    valid = l.any(1) & r.any(1)
    if not valid.any():
        return {}, "no shared rows"
    rows = rows[valid]
    x = 127-l[valid,::-1].argmax(1)
    y = r[valid].argmax(1)
    if np.any(y <= x+1) or x.min()<1 or y.max()>126:
        return {}, "ambiguous"
    left_edges = x + offsets(a[rows[:,None], x[:,None]+OFFSETS])
    right_edges = y - offsets(a[rows[:,None], y[:,None]-OFFSETS])
    result = {}
    for method, u, v in zip(METHODS,left_edges,right_edges):
        k = np.argmin(v-u)
        result[method] = (float(v[k]-u[k]), int(rows[k]), float(u[k]), float(v[k]))
    return result, "ok"
