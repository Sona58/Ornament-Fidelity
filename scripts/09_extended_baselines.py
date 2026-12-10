#!/usr/bin/env python
"""Revision experiment (reviewer comments 2 and 4):

  (a) extended compact-contour baselines (polynomial/Bezier, B-spline, piecewise-linear, sigmoid, minimum-jerk, DCT,
      richer oscillation models) scored on the SAME segments as the paper;
  (b) storage in bits/bytes per segment, incl. quantised-parameter reconstruction error;
  (c) encoding and decoding cost per segment (wall-clock, this machine); optional PennyLane CV-simulation cost.

Needs only a finished results folder (segments_contours.npz, segments.csv, fit_results.csv) -- NOT the Saraga audio.

    python scripts\\09_extended_baselines.py --results results_iw --out results_ext
    python scripts\\09_extended_baselines.py --results results_iw --out results_ext --cv-timing   (needs pennylane)
    add --max-segments 300 for a quick test
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ornfid import models as M, models_ext as X, stats  # noqa: E402
from ornfid.pipeline import load_results, log  # noqa: E402

N_PARAMS_ALL = {**{k: v for k, v in M.N_PARAMS.items() if v is not None}, **X.N_PARAMS_EXT}
HEADLINE = {"glide": "plateau_ramp", "osc": "sinusoid_drift"}   # Module 1+ in the paper
# nominal bit budget per stored value (see paper Section 4.x): pitch values 5-cent step over 7200 cents = 11 bits;
# time fractions 6 bits; frequency 0.05 Hz step over 0.8-7 Hz = 7 bits; amplitude/slope/coefficients 10 bits.
BITS_PER_VALUE = 10
BITS_GLIDE = {"linear": 2 * 11, "plateau_ramp": 2 * 11 + 2 * 6, "plateau_cosine": 2 * 11 + 2 * 6,
              "plateau_quintic": 2 * 11 + 2 * 6, "cosine_module1": 2 * 11, "tet12_notes": 2 * 8, "shruti22_notes": 2 * 8}
BITS_OSC = {"steady_free": 11, "linear_drift": 2 * 11, "sinusoid_module1": 7 + 3 * 10, "sinusoid_drift": 7 + 4 * 10,
            "tet12_note": 8, "shruti22_note": 8}


def n_bits(kind, model, n_frames, snap_runs=None):
    if model == "tet12_framesnap":
        return 8 * n_frames                      # one 8-bit symbol per 10 ms frame
    if model == "tet12_framesnap_rle":
        return (8 + 9) * snap_runs               # run-length coded (symbol, length)
    tab = BITS_GLIDE if kind == "glide" else BITS_OSC
    if model in tab:
        return tab[model]
    return N_PARAMS_ALL[model] * BITS_PER_VALUE


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def aicc(y, p, k):
    n = len(y)
    sse = float(((y - p) ** 2).sum())
    ne = max(n / 5.0, k + 3.0)
    aic = ne * np.log(max(sse / n, 1e-12)) + 2 * k
    return aic + 2 * k * (k + 1) / (ne - k - 1)


def quantised_glide_rmse(y):
    """Hold-ramp-hold and linear glide with parameters quantised as budgeted (pitch 5 cents, time 1/64)."""
    p = M.glide_params(y)
    n = len(y)
    u = np.linspace(0, 1, n)
    q = lambda v, s: np.round(v / s) * s
    a, b, t1, t2 = q(p["start"], 5), q(p["end"], 5), np.clip(q(p["onset"], 1 / 64), 0, 1), np.clip(q(p["offset"], 1 / 64), 0, 1)
    if t2 <= t1:
        t2 = min(1.0, t1 + 1 / 64)
    phi = np.clip((u - t1) / (t2 - t1), 0, 1)
    hrh = a * (1 - phi) + b * phi
    lin = M.fit_glide(y)["linear"]
    # linear: recover end points from the fit, quantise
    la, lb = q(lin[0], 5), q(lin[-1], 5)
    linq = la * (1 - u) + lb * u
    return rmse(y, hrh), rmse(y, linq)


def snap_runs(y):
    s = M.snap_12tet(y)
    return int(1 + np.count_nonzero(np.diff(s)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="finished results folder, e.g. results_iw")
    ap.add_argument("--out", type=Path, default=Path("results_ext"))
    ap.add_argument("--max-segments", type=int, default=None)
    ap.add_argument("--timing-n", type=int, default=300, help="segments per kind used for timing")
    ap.add_argument("--cv-timing", action="store_true", help="also time the PennyLane CV simulation (needs pennylane)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    contours, seg, base, _ = load_results(a.results)
    ids = list(range(len(contours)))
    if a.max_segments:
        ids = ids[: a.max_segments]
    rows, qrows = [], []
    t0 = time.time()
    for n_done, i in enumerate(ids, 1):
        y, kind = contours[i], seg.ornament.iloc[i]
        for name, p in X.fit_segment_ext(kind, y).items():
            rows.append(dict(seg_id=i, rec_id=seg.rec_id.iloc[i], ornament=kind, model=name, rmse=rmse(y, p),
                             mae=float(np.mean(np.abs(y - p))), p95_abs=float(np.percentile(np.abs(y - p), 95)),
                             aicc=aicc(y, p, N_PARAMS_ALL[name])))
        if kind == "glide":
            h, l = quantised_glide_rmse(y)
            qrows.append(dict(seg_id=i, n_frames=len(y), hrh_q=h, linear_q=l, runs=snap_runs(y)))
        if n_done % 500 == 0:
            log(f"{n_done}/{len(ids)} segments  ({time.time() - t0:.0f}s)")
    ext = pd.DataFrame(rows)
    keep = base[base.seg_id.isin(ids)][["seg_id", "rec_id", "ornament", "model", "rmse", "mae", "p95_abs", "aicc"]]
    allres = pd.concat([keep, ext], ignore_index=True)
    allres.to_csv(a.out / "fit_results_extended.csv", index=False)

    # ---- (a) comparison table with storage
    summ = stats.summarize(allres)
    summ["values_stored"] = summ.model.map(lambda m: N_PARAMS_ALL.get(m, np.nan))
    fs = {"glide": float(np.median([len(contours[i]) for i in ids if seg.ornament.iloc[i] == "glide"])),
          "osc": 200.0}
    summ.loc[summ.model == "tet12_framesnap", "values_stored"] = summ.ornament.map(fs)
    summ.to_csv(a.out / "summary_extended.csv", index=False)
    # win rates of the paper's Module 1+ model against every other model, segment level and recording level
    wr = []
    for kind, ref in HEADLINE.items():
        d = allres[allres.ornament == kind]
        seg_p = d.pivot_table(index="seg_id", columns="model", values="rmse")
        rec_p = d.pivot_table(index="rec_id", columns="model", values="rmse", aggfunc="mean")
        for m in seg_p.columns:
            if m == ref:
                continue
            diff = (rec_p[m] - rec_p[ref]).dropna()
            wr.append(dict(ornament=kind, reference=ref, model=m, values_stored=N_PARAMS_ALL.get(m, np.nan),
                           segment_winrate_reference=float((seg_p[ref] < seg_p[m]).mean()),
                           median_rec_diff=float(diff.median())))
    pd.DataFrame(wr).to_csv(a.out / "reference_vs_all.csv", index=False)
    # AICc winners among ALL parametric models
    param = {k: [m for m in d.model.unique() if m in N_PARAMS_ALL] for k, d in allres.groupby("ornament")}
    aw = []
    for kind, ms in param.items():
        w = allres[(allres.ornament == kind) & allres.model.isin(ms)].pivot_table(index="seg_id", columns="model", values="aicc")
        vc = w.idxmin(axis=1).value_counts(normalize=True)
        aw += [dict(ornament=kind, model=m, share_best_aicc=float(vc.get(m, 0))) for m in ms]
    pd.DataFrame(aw).to_csv(a.out / "aicc_winners_extended.csv", index=False)

    # ---- (b) storage in bits
    q = pd.DataFrame(qrows)
    brow = []
    g = allres[allres.ornament == "glide"]
    nfr = {i: len(contours[i]) for i in ids}
    runs = dict(zip(q.seg_id, q.runs))
    for model in sorted(g.model.unique()):
        d = g[g.model == model]
        if model == "tet12_framesnap":
            bits = np.array([n_bits("glide", model, nfr[s]) for s in d.seg_id])
            b2 = np.array([n_bits("glide", "tet12_framesnap_rle", nfr[s], runs[s]) for s in d.seg_id])
            brow.append(dict(ornament="glide", model="tet12_framesnap_rle", median_bits=float(np.median(b2)),
                             median_bytes=float(np.median(b2) / 8), median_rmse=float(d.rmse.median())))
        else:
            bits = np.array([n_bits("glide", model, nfr[s]) for s in d.seg_id])
        brow.append(dict(ornament="glide", model=model, median_bits=float(np.median(bits)),
                         median_bytes=float(np.median(bits) / 8), median_rmse=float(d.rmse.median())))
    raw = 32 * np.array([nfr[s] for s in q.seg_id])
    brow.append(dict(ornament="glide", model="raw_float32_contour", median_bits=float(np.median(raw)),
                     median_bytes=float(np.median(raw) / 8), median_rmse=0.0))
    for kind in ("osc",):
        for model in sorted(allres[allres.ornament == kind].model.unique()):
            bits = n_bits(kind, model, 200)
            brow.append(dict(ornament=kind, model=model, median_bits=bits, median_bytes=bits / 8,
                             median_rmse=float(allres[(allres.ornament == kind) & (allres.model == model)].rmse.median())))
        brow.append(dict(ornament=kind, model="raw_float32_contour", median_bits=32 * 200, median_bytes=800.0, median_rmse=0.0))
    pd.DataFrame(brow).to_csv(a.out / "storage_bits.csv", index=False)
    qs = dict(n=len(q), hrh_float_median=float(g[g.model == "plateau_ramp"].rmse.median()),
              hrh_quantised_median=float(q.hrh_q.median()), linear_float_median=float(g[g.model == "linear"].rmse.median()),
              linear_quantised_median=float(q.linear_q.median()), median_snap_runs=float(q.runs.median()),
              median_frames=float(q.n_frames.median()))
    (a.out / "quantisation.json").write_text(json.dumps(qs, indent=2))

    # ---- (c) encode / decode cost
    rng = np.random.default_rng(0)
    trows = []
    for kind in ("glide", "osc"):
        pool = [i for i in range(len(contours)) if seg.ornament.iloc[i] == kind]
        pick = rng.choice(pool, min(a.timing_n, len(pool)), replace=False)
        for label, fn in (("base", lambda y, k=kind: M.fit_segment(k, y)), ("extended", lambda y, k=kind: X.fit_segment_ext(k, y))):
            t = []
            for i in pick:
                s0 = time.perf_counter(); fn(contours[i]); t.append(time.perf_counter() - s0)
            trows.append(dict(ornament=kind, what=f"encode: all {label} models fitted (ms per segment, median)",
                              value=1e3 * float(np.median(t))))
    # decode: evaluate closed-form trajectories on a typical grid
    n = 53; u = np.linspace(0, 1, n); tt = np.arange(200) * 0.01
    dec = {"glide linear (2 values)": lambda: 0 * u + 100 * (1 - u) + 400 * u,
           "glide hold-ramp-hold (4 values)": lambda: (lambda phi: 100 * (1 - phi) + 400 * phi)(np.clip((u - .1) / .7, 0, 1)),
           "osc sinusoid+drift (5 values)": lambda: 600 + 20 * tt + 40 * np.sin(2 * np.pi * 4.5 * tt + 0.3)}
    for name, f in dec.items():
        reps = 20000
        s0 = time.perf_counter()
        for _ in range(reps):
            f()
        trows.append(dict(ornament="decode", what=f"decode {name} (microseconds per segment)", value=1e6 * (time.perf_counter() - s0) / reps))
    if a.cv_timing:
        try:
            import pennylane as qml
            dev = qml.device("default.gaussian", wires=1)

            @qml.qnode(dev)
            def disp(al):
                qml.Displacement(al, 0.0, wires=0)
                return qml.expval(qml.QuadX(0))
            path = 100 + 300 * np.clip((u - .1) / .7, 0, 1)
            s0 = time.perf_counter()
            for _ in range(5):
                [disp(float(v / 35.8 / 2)) for v in path]
            trows.append(dict(ornament="decode", what="decode hold-ramp-hold via PennyLane CV simulation (microseconds per segment)",
                              value=1e6 * (time.perf_counter() - s0) / 5))
        except Exception as e:  # noqa: BLE001
            log(f"CV timing skipped: {e}")
    pd.DataFrame(trows).to_csv(a.out / "cost_timing.csv", index=False)
    (a.out / "machine.json").write_text(json.dumps(dict(python=sys.version, platform=platform.platform(),
                                                        processor=platform.processor(), numpy=np.__version__), indent=2))
    show = summ[["ornament", "model", "values_stored", "rmse_median", "rmse_median_ci_lo", "rmse_median_ci_hi"]]
    log(show.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    log("\nDone. Share the whole folder: " + str(a.out.resolve()))


if __name__ == "__main__":
    main()
