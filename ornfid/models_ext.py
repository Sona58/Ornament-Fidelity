"""Extended baselines (revision): other established compact pitch-contour representations.

Every model stores a small number of real values per segment ("values stored"), like the
original Module 1 / Module 1+ models, so the comparison can be read at matched storage.
All are least-squares fits to the reference contour y (cents), n frames at 10 ms.

Glide-type (segment is one monotone excursion):
  poly2 / poly3 / poly4         polynomial in normalised time; poly3 == cubic Bezier with equally
                                spaced control abscissae (Bernstein form), poly2 == quadratic Bezier
  bspline4 / bspline5 / bspline6  cubic B-spline least-squares fit with k coefficients (uniform knots);
                                bspline4 == cubic Bezier, bspline5/6 add interior knots
  pwl2                          continuous piecewise-linear, 2 segments, free knot (4 values)
  pwl3                          continuous piecewise-linear, 3 segments, free knots (6 values)
  sigmoid                       logistic/tanh ramp, free centre and width (4 values) -- smooth S-shape
  plateau_quintic               hold - minimum-jerk (smootherstep) ramp - hold (4 values)
  dct3 / dct4 / dct6            truncated DCT-II, k coefficients (generic transform-coding baseline)

Oscillation-type:
  poly3                         cubic polynomial (4 values): is the window just a curved drift?
  bspline5 / bspline6           cubic B-spline with k coefficients (5, 6 values)
  dct5 / dct7                   truncated DCT, k coefficients
  sinusoid_am_drift             sinusoid with drift and linearly varying amplitude (6 values)
  sinusoid_2harm_drift          sinusoid + 2nd harmonic + drift (7 values): flatter-topped, plateau-like waves

The CV container is path-agnostic: any real-valued path is realisable as a displacement schedule,
so these are alternative *paths*, not alternative formalisms (see paper, Section 3).
"""
from __future__ import annotations

import numpy as np
from scipy.fft import dct, idct
from scipy.interpolate import make_lsq_spline
from scipy.optimize import minimize_scalar

from .models import _fit_plateau, _ends  # noqa: F401  (re-use the original grid fit)

GLIDE_EXT = ["poly2", "poly3", "poly4", "bspline5", "bspline6", "pwl2", "pwl3", "sigmoid",
             "plateau_quintic", "dct3", "dct4", "dct6"]
OSC_EXT = ["poly3", "bspline5", "bspline6", "dct5", "dct7", "sinusoid_am_drift", "sinusoid_2harm_drift"]

N_PARAMS_EXT = {"poly2": 3, "poly3": 4, "poly4": 5, "bspline5": 5, "bspline6": 6, "pwl2": 4, "pwl3": 6,
                "sigmoid": 4, "plateau_quintic": 4, "dct3": 3, "dct4": 4, "dct6": 6, "dct5": 5, "dct7": 7,
                "sinusoid_am_drift": 7,        # c, drift, A, phi, f + amplitude slope + phase-quadrature slope
                "sinusoid_2harm_drift": 7}     # c, drift, A1, phi1, f, A2, phi2


def _u(n):
    return np.linspace(0.0, 1.0, n)


def _poly(y, deg):
    u = _u(len(y))
    return np.polyval(np.polyfit(u, y, deg), u)


def _bspline(y, k):
    """Cubic least-squares B-spline with k coefficients (k >= 4) on a uniform knot grid."""
    n = len(y)
    u = _u(n)
    n_int = k - 4
    interior = np.linspace(0, 1, n_int + 2)[1:-1] if n_int > 0 else np.array([])
    t = np.r_[[0.0] * 4, interior, [1.0] * 4]
    return make_lsq_spline(u, y, t, k=3)(u)


def _dct(y, k):
    c = dct(y, type=2, norm="ortho")
    c[k:] = 0.0
    return idct(c, type=2, norm="ortho")


def _pwl(y, n_seg):
    """Continuous piecewise-linear with free interior knots; knots by coarse grid + coordinate refinement,
    node heights by closed-form least squares (hat-function basis)."""
    n = len(y)
    u = _u(n)

    def fit(knots):
        nodes = np.r_[0.0, np.sort(knots), 1.0]
        A = np.column_stack([np.interp(u, nodes, np.eye(len(nodes))[j]) for j in range(len(nodes))])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        p = A @ coef
        return float(((y - p) ** 2).sum()), p

    if n_seg == 2:
        grid = np.linspace(0.1, 0.9, 17)
        best = min(grid, key=lambda g: fit([g])[0])
        res = minimize_scalar(lambda g: fit([g])[0], bounds=(max(0.05, best - 0.05), min(0.95, best + 0.05)),
                              method="bounded")
        return fit([res.x])[1]
    # 3 segments, 2 knots: coarse grid, then one round of coordinate refinement
    g1 = np.linspace(0.1, 0.6, 11)
    g2 = np.linspace(0.4, 0.9, 11)
    best, k = np.inf, (0.33, 0.66)
    for a in g1:
        for b in g2:
            if b - a < 0.1:
                continue
            s = fit([a, b])[0]
            if s < best:
                best, k = s, (a, b)
    for _ in range(2):
        r1 = minimize_scalar(lambda a: fit([a, k[1]])[0] if k[1] - a > 0.05 else 1e18,
                             bounds=(0.05, 0.85), method="bounded")
        k = (r1.x, k[1])
        r2 = minimize_scalar(lambda b: fit([k[0], b])[0] if b - k[0] > 0.05 else 1e18,
                             bounds=(0.15, 0.95), method="bounded")
        k = (k[0], r2.x)
    return fit(list(k))[1]


def _sigmoid(y):
    """a + (b-a) * S((u-c)/w), S = logistic; (c, w) on a grid, (a, b) closed form."""
    u = _u(len(y))
    best, pred = np.inf, None
    for c in np.linspace(0.15, 0.85, 15):
        for w in (0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.22):
            s = 1.0 / (1.0 + np.exp(-(u - c) / w))
            s = (s - s[0]) / max(s[-1] - s[0], 1e-9)       # pin the ends to 0 and 1
            A = np.column_stack([1 - s, s])
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            p = A @ coef
            sse = float(((y - p) ** 2).sum())
            if sse < best:
                best, pred = sse, p
    return pred


def fit_glide_ext(y: np.ndarray) -> dict:
    p = {"poly2": _poly(y, 2), "poly3": _poly(y, 3), "poly4": _poly(y, 4),
         "bspline5": _bspline(y, 5), "bspline6": _bspline(y, 6),
         "pwl2": _pwl(y, 2), "pwl3": _pwl(y, 3), "sigmoid": _sigmoid(y)}
    # smootherstep (minimum-jerk) ramp inside hold-ramp-hold
    n = len(y)
    u = _u(n)
    best, pred = np.inf, None
    for t1 in np.linspace(0.0, 0.45, 19):
        for t2 in np.linspace(0.55, 1.0, 19):
            phi = np.clip((u - t1) / (t2 - t1), 0, 1)
            phi = phi ** 3 * (phi * (phi * 6 - 15) + 10)
            A = np.column_stack([1 - phi, phi])
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            q = A @ coef
            sse = float(((y - q) ** 2).sum())
            if sse < best:
                best, pred = sse, q
    p["plateau_quintic"] = pred
    for k in (3, 4, 6):
        p[f"dct{k}"] = _dct(y, k)
    return p


def _sin_fit(y, dt, cols_fn, f_lo=None, f_hi=7.0):
    t = np.arange(len(y)) * dt
    f_lo = min(0.8, 2.0 / (len(y) * dt)) if f_lo is None else f_lo
    T = len(y) * dt
    tn = t / T

    def sse(f):
        A = cols_fn(t, tn, f)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        fit = A @ coef
        r = y - fit
        return float(r @ r), fit

    grid = np.arange(f_lo, f_hi, 0.05)
    best = grid[int(np.argmin([sse(f)[0] for f in grid]))]
    res = minimize_scalar(lambda f: sse(f)[0], bounds=(max(f_lo, best - 0.06), min(f_hi, best + 0.06)),
                          method="bounded")
    return sse(res.x)[1]


def fit_osc_ext(y: np.ndarray, dt: float = 0.01) -> dict:
    def am(t, tn, f):
        s, c = np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)
        return np.column_stack([np.ones_like(t), tn, s, c, tn * s, tn * c])

    def h2(t, tn, f):
        s, c = np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)
        s2, c2 = np.sin(4 * np.pi * f * t), np.cos(4 * np.pi * f * t)
        return np.column_stack([np.ones_like(t), tn, s, c, s2, c2])

    return {"poly3": _poly(y, 3), "bspline5": _bspline(y, 5), "bspline6": _bspline(y, 6),
            "dct5": _dct(y, 5), "dct7": _dct(y, 7),
            "sinusoid_am_drift": _sin_fit(y, dt, am), "sinusoid_2harm_drift": _sin_fit(y, dt, h2)}


def fit_segment_ext(kind: str, y: np.ndarray, dt: float = 0.01):
    return fit_glide_ext(y) if kind == "glide" else fit_osc_ext(y, dt)
