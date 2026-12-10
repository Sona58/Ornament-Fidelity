#!/usr/bin/env python
"""Annotation-free, fully reproducible validation of detectors and of the model comparison.

Human labels are subjective and culture-dependent; this script replaces them as the *primary* validity evidence with
three checks anyone can rerun from a seed (no corpus needed for A and B):

 A. DETECTOR RECOVERY. Synthetic voiced runs contain ornaments with KNOWN position and parameters (glides of known shape,
    oscillations of known frequency/amplitude) between stable notes, plus tracker-like noise (10-cent stair-stepping,
    Gaussian jitter SD calibrated to the corpus stable-note SD of 7 cents, rare outliers) and HARD NEGATIVES (instant note
    jumps, slow wander, sub-threshold wiggles, drifting notes). Reports recall, precision, boundary error per ornament type
    and per difficulty (noise level), by temporal-overlap matching (IoU >= 0.5).
 B. SHAPE IDENTIFIABILITY. For glides generated from each true family (linear, cosine, hold-ramp-hold, cubic, smooth sigmoid)
    the pipeline (same detectors, same cleaning, same fitters, base + extended models) must favour the TRUE family; reports
    which model wins, per family, and the confusion matrix. If the method could not recover the generating shape, the
    paper's shape ranking would be an artefact of the method.
 C. SURROGATE NULL (needs the corpus; optional --saraga-root). Phase-randomised surrogates of every real voiced run keep
    the amplitude spectrum and destroy gesture structure; the detection rate on surrogates is the false-positive floor
    against which the real detection rate is compared.

    python scripts\\12_synthetic_validation.py --out results_synth --n-runs 400
    python scripts\\12_synthetic_validation.py --out results_synth --n-runs 400 --saraga-root <ROOT> --exclude-list data_lists\\exclude_recordings.txt
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ornfid import detect, models as M, models_ext as X, preprocess as pp  # noqa: E402

DT = 0.01
NOISE = {"low": 4.0, "corpus": 7.0, "high": 12.0}      # Gaussian jitter SD (cents); corpus = measured stable-note SD
SHAPES = ["linear", "cosine", "hold_ramp_hold", "cubic", "sigmoid"]
TRUE_TO_MODELS = {"linear": ["linear"], "cosine": ["cosine_module1"], "hold_ramp_hold": ["plateau_ramp"],
                  "cubic": ["poly3", "bspline5", "bspline6"], "sigmoid": ["sigmoid"]}


def glide_path(shape, n, rng):
    u = np.linspace(0, 1, n)
    if shape == "linear":
        return u
    if shape == "cosine":
        return (1 - np.cos(np.pi * u)) / 2
    if shape == "hold_ramp_hold":
        t1 = rng.uniform(0.1, 0.3); t2 = rng.uniform(0.7, 0.9)
        return np.clip((u - t1) / (t2 - t1), 0, 1)
    if shape == "cubic":                 # asymmetric cubic (not a smoothstep): c1 u + c2 u^2 + c3 u^3 with phi(1)=1
        c1, c2 = rng.uniform(0.2, 0.8), rng.uniform(-0.5, 0.5)
        p = c1 * u + c2 * u ** 2 + (1 - c1 - c2) * u ** 3
        return p
    if shape == "sigmoid":
        c, w = rng.uniform(0.35, 0.65), rng.uniform(0.06, 0.12)
        s = 1 / (1 + np.exp(-(u - c) / w)); return (s - s[0]) / (s[-1] - s[0])
    raise ValueError(shape)


def tracker(y, rng, sd):
    """Tracker-like observation: Gaussian jitter, 10-cent stair-stepping, rare +-30..60 cent outliers."""
    z = y + rng.normal(0, sd, y.size)
    z = np.round(z / 10.0) * 10.0
    out = rng.random(z.size) < 0.003
    z[out] += rng.choice([-1, 1], out.sum()) * rng.uniform(30, 60, out.sum())
    return z


def build_run(rng, sd, shape_pool=SHAPES, with_ornaments=True):
    """One synthetic voiced run. Returns (clean_truth_contour, events) ; events = dicts with kind,i0,i1,params."""
    segs, events, pos = [], [], 0
    pitch = rng.uniform(0, 600)
    def hold(sec, drift=0.0):
        nonlocal pos, pitch
        n = int(sec / DT); t = np.arange(n) * DT
        segs.append(pitch + drift * t); pos += n
    hold(rng.uniform(0.6, 1.2))
    for _ in range(rng.integers(4, 8)):
        r = rng.random()
        if r < 0.28 and with_ornaments:                          # glide
            shape = rng.choice(shape_pool); n = int(rng.uniform(0.6, 2.0) / DT)
            ex = rng.choice([-1, 1]) * rng.uniform(120, 700)
            ph = glide_path(shape, n, rng); segs.append(pitch + ex * ph)
            events.append(dict(kind="glide", i0=pos, i1=pos + n - 1, shape=shape, excursion=ex)); pos += n; pitch += ex
        elif r < 0.50 and with_ornaments:                        # oscillation (centred on current pitch)
            n = int(rng.uniform(2.0, 4.0) / DT); t = np.arange(n) * DT
            f, a, ph = rng.uniform(1.4, 6.0), rng.uniform(25, 120), rng.uniform(0, 2 * np.pi)
            segs.append(pitch + a * np.sin(2 * np.pi * f * t + ph))
            events.append(dict(kind="osc", i0=pos, i1=pos + n - 1, freq=f, amp=a)); pos += n
        elif r < 0.62:                                           # NEGATIVE: instant note jump
            pitch += rng.choice([-1, 1]) * rng.uniform(100, 500); hold(rng.uniform(0.6, 1.5))
        elif r < 0.74:                                           # NEGATIVE: slow wander (<0.5 Hz, up to 60 cents)
            n = int(rng.uniform(2.0, 4.0) / DT); t = np.arange(n) * DT
            segs.append(pitch + rng.uniform(15, 60) * np.sin(2 * np.pi * rng.uniform(0.1, 0.45) * t + rng.uniform(0, 6)))
            events.append(dict(kind="neg_wander", i0=pos, i1=pos + n - 1)); pos += n
        elif r < 0.86:                                           # NEGATIVE: sub-threshold wiggle (<12 cents)
            n = int(rng.uniform(2.0, 3.0) / DT); t = np.arange(n) * DT
            segs.append(pitch + rng.uniform(3, 9) * np.sin(2 * np.pi * rng.uniform(2, 6) * t))
            events.append(dict(kind="neg_wiggle", i0=pos, i1=pos + n - 1)); pos += n
        else:
            hold(rng.uniform(0.6, 1.5), drift=rng.uniform(-15, 15))
        # flanking stable note
        if rng.random() < 0.8: hold(rng.uniform(0.5, 1.2))
    return np.concatenate(segs), events


def iou(a0, a1, b0, b1):
    inter = max(0, min(a1, b1) - max(a0, b0) + 1); union = (a1 - a0 + 1) + (b1 - b0 + 1) - inter
    return inter / union


def run_pipeline(clean, rng, sd):
    obs = tracker(clean, rng, sd)
    y = pp.clean_run(obs)
    g = detect.detect_glides(y, detect.GlideParams())
    o = detect.detect_oscillations(y, detect.OSC_PRESETS["interior-wide"])
    return y, g, o


def part_A_B(n_runs, seed):
    rng = np.random.default_rng(seed)
    rowsA, rowsB, conf = [], [], {}
    for level, sd in NOISE.items():
        counts = dict(glide=[0, 0, 0], osc=[0, 0, 0], osc_tp_det=0)              # true events, detected&matched, total detections
        bound = {"glide": [], "osc": []}; fp_neg = {"neg_wander": [0, 0], "neg_wiggle": [0, 0]}
        for _ in range(n_runs):
            clean, ev = build_run(rng, sd)
            y, g, o = run_pipeline(clean, rng, sd)
            for kind, dets in (("glide", g), ("osc", o)):
                counts[kind][2] += len(dets); used = set()
                if kind == "osc":
                    # oscillation detector emits non-overlapping 2 s windows inside a longer event: a detection is correct if
                    # >= 50% of it lies inside a true oscillation; an event is recalled if >= 1 correct detection lies in it
                    ov = lambda d, e: max(0, min(d["i1"], e["i1"]) - max(d["i0"], e["i0"]) + 1) / (d["i1"] - d["i0"] + 1)
                    oev = [e for e in ev if e["kind"] == "osc"]
                    counts[kind][0] += len(oev)
                    counts[kind][1] += sum(any(ov(d, e) >= 0.5 for d in dets) for e in oev)
                    counts["osc_tp_det"] = counts.get("osc_tp_det", 0) + sum(any(ov(d, e) >= 0.5 for e in oev) for d in dets)
                    for e in [e for e in ev if e["kind"].startswith("neg_")]:
                        fp_neg[e["kind"]][0] += 1
                        if any(iou(e["i0"], e["i1"], d["i0"], d["i1"]) > 0.1 for d in dets): fp_neg[e["kind"]][1] += 1
                    continue
                for e in [e for e in ev if e["kind"] == kind]:
                    counts[kind][0] += 1
                    best = max(((iou(e["i0"], e["i1"], d["i0"], d["i1"]), k) for k, d in enumerate(dets)), default=(0, -1))
                    if best[0] >= 0.5:
                        counts[kind][1] += 1; d = dets[best[1]]; used.add(best[1])
                        bound[kind].append(0.5 * (abs(d["i0"] - e["i0"]) + abs(d["i1"] - e["i1"])) * DT)
                        if kind == "glide" and level == "corpus":     # part B on the matched events
                            seg = y[d["i0"]:d["i1"] + 1]
                            p = {**M.fit_glide(seg), **X.fit_glide_ext(seg)}
                            rm = {m: float(np.sqrt(np.mean((seg - v) ** 2))) for m, v in p.items()
                                  if m not in ("tet12_notes", "shruti22_notes", "tet12_framesnap")}
                            rowsB.append(dict(true=e["shape"], **rm))
        for kind in ("glide", "osc"):
            T, TP, N = counts[kind]
            if kind == "osc": TP_prec = counts.get("osc_tp_det", 0)
            else: TP_prec = TP
            rowsA.append(dict(noise=level, noise_sd_cents=sd, ornament=kind, true_events=T, recall=TP / T if T else np.nan,
                              detections=N, precision_vs_truth=TP_prec / N if N else np.nan,
                              median_boundary_error_s=float(np.median(bound[kind])) if bound[kind] else np.nan))
        for k, (n, f) in fp_neg.items():
            rowsA.append(dict(noise=level, noise_sd_cents=sd, ornament=k, true_events=n, recall=np.nan, detections=f,
                              precision_vs_truth=np.nan, median_boundary_error_s=np.nan, false_fire_rate=f / n if n else np.nan))
    return pd.DataFrame(rowsA), pd.DataFrame(rowsB)


GROUPS = {"2 values": ["linear", "cosine_module1"],
          "4 values": ["plateau_ramp", "plateau_cosine", "plateau_quintic", "poly3", "pwl2", "sigmoid", "dct4"]}
TRUE_FAMILY_MODEL = {"linear": {"2 values": "linear"}, "cosine": {"2 values": "cosine_module1"},
                     "hold_ramp_hold": {"4 values": "plateau_ramp"}, "cubic": {"4 values": "poly3"}, "sigmoid": {"4 values": "sigmoid"}}


def part_B_summary(B):
    """Identifiability at MATCHED storage: higher-capacity models (B-splines, 3-segment PWL) trivially win overall, so
    the question is whether the true family wins among models with the same number of stored values."""
    rows = []
    for true, g in B.groupby("true"):
        for grp, ms in GROUPS.items():
            med = g[ms].median(); win = g[ms].idxmin(axis=1).value_counts(normalize=True)
            tm = TRUE_FAMILY_MODEL[true].get(grp)
            rows.append(dict(true_family=true, storage=grp, n_events=len(g), winner_by_median=med.idxmin(),
                             winner_median_rmse=float(med.min()), true_model=tm or "",
                             true_model_median_rmse=float(med[tm]) if tm else np.nan,
                             top_segment_winner=win.index[0], top_segment_winner_share=float(win.iloc[0]),
                             **{f"med_{m}": float(med[m]) for m in ms}))
    return pd.DataFrame(rows)


def phase_randomise(y, rng):
    d = y - y.mean(); F = np.fft.rfft(d); ph = rng.uniform(0, 2 * np.pi, F.size); ph[0] = 0
    if y.size % 2 == 0: ph[-1] = 0
    return np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=y.size) + y.mean()


def part_C(root, excl, seed, max_rec, allow_est=False, used_from=None):
    from ornfid import io_saraga as io
    from ornfid.pipeline import prepare_recording, log
    rng = np.random.default_rng(seed)
    recs = io.find_recordings(Path(root))
    log(f"[C] found {len(recs)} recordings with pitch files under {root}")
    recs = io.apply_lists(recs, Path(root), None, excl, False, log)
    log(f"[C] using {len(recs)} recordings after the exclude list")
    if used_from:
        rc = pd.read_csv(Path(used_from) / "recordings.csv")
        keep = set(rc[rc.used.astype(bool)].rec_id)
        recs = [r for r in recs if r.rec_id in keep]
        log(f"[C] restricted to the {len(recs)} recordings marked used=True in {used_from}\\recordings.csv")
    if max_rec:
        recs = recs[:max_rec]
    rows, skipped = [], dict(no_tonic=0, unreadable=0, short=0)
    for k, r in enumerate(recs, 1):
        try:
            t, f0 = io.read_pitch(r.pitch_file)
        except Exception as e:  # noqa: BLE001
            log(f"[C] {r.rec_id} unreadable pitch file: {e}"); skipped["unreadable"] += 1; continue
        tonic = io.read_tonic(r)
        if tonic is None:
            if not allow_est:
                skipped["no_tonic"] += 1; continue
            tonic = io.estimate_tonic_from_histogram(f0[f0 > 0])
        prepared, vs = prepare_recording(t, f0, tonic)
        if vs < 30:
            skipped["short"] += 1; continue
        n = {"real": [0, 0, 0.0], "surrogate": [0, 0, 0.0]}
        for y, _ in prepared:
            for lab, yy in (("real", y), ("surrogate", pp.clean_run(phase_randomise(y, rng)))):
                n[lab][0] += len(detect.detect_glides(yy, detect.GlideParams()))
                n[lab][1] += len(detect.detect_oscillations(yy, detect.OSC_PRESETS["interior-wide"]))
                n[lab][2] += len(yy) * DT / 60
        for lab, (g, o, mins) in n.items():
            rows.append(dict(rec=r.rec_id, kind=lab, glides=g, osc=o, minutes=mins))
        log(f"[C {k}/{len(recs)}] {r.rec_id}: real glides={n['real'][0]} osc={n['real'][1]} | surrogate glides={n['surrogate'][0]} osc={n['surrogate'][1]}")
    log(f"[C] skipped: {skipped}")
    if not rows:
        raise SystemExit("Part C: no recording could be analysed (see the skipped counts above). If 'no_tonic' is large, "
                         "check the tonic files or add --allow-estimated-tonic.")
    d = pd.DataFrame(rows)
    s = d.groupby("kind")[["glides", "osc", "minutes"]].sum(); s["glides_per_min"] = s.glides / s.minutes; s["osc_per_min"] = s.osc / s.minutes
    # paired comparison across recordings (glides only: the oscillation detector is spectral, so a spectrum-preserving
    # surrogate is not a valid null for it and its rates are reported for completeness only)
    from scipy.stats import wilcoxon
    pv = d.assign(gpm=d.glides / d.minutes, opm=d.osc / d.minutes).pivot(index="rec", columns="kind", values="gpm")
    try:
        w = wilcoxon(pv["real"], pv["surrogate"])
        s.attrs["wilcoxon_glides_p"] = float(w.pvalue)
        log(f"[C] glides/min per recording, real vs surrogate: median {pv.real.median():.2f} vs {pv.surrogate.median():.2f}; "
            f"real > surrogate in {(pv.real > pv.surrogate).mean():.0%} of recordings; Wilcoxon p = {w.pvalue:.2g}")
        (Path("results_synth") / "C_glide_paired.txt").write_text(
            f"n={len(pv)} median_real={pv.real.median():.3f} median_surrogate={pv.surrogate.median():.3f} "
            f"share_real_gt_surrogate={(pv.real > pv.surrogate).mean():.3f} wilcoxon_p={w.pvalue:.3g}\n")
    except Exception as e:  # noqa: BLE001
        log(f"[C] paired test skipped: {e}")
    return d, s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results_synth")); ap.add_argument("--n-runs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--saraga-root", type=Path); ap.add_argument("--exclude-list")
    ap.add_argument("--max-recordings", type=int, default=None)
    ap.add_argument("--allow-estimated-tonic", action="store_true")
    ap.add_argument("--used-from", type=Path, help="results folder (e.g. results_iw) whose recordings.csv defines the 98 used recordings")
    ap.add_argument("--skip-ab", action="store_true", help="skip parts A and B (already done)")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    if not a.skip_ab:
        A, B = part_A_B(a.n_runs, a.seed)
        A.to_csv(a.out / "A_detector_recovery.csv", index=False); B.to_csv(a.out / "B_per_event_rmse.csv", index=False)
        S = part_B_summary(B); S.to_csv(a.out / "B_shape_identifiability.csv", index=False)
        pd.set_option("display.width", 220); print(A.round(3).to_string(index=False)); print(S.round(1).to_string(index=False))
    if a.saraga_root:
        d, s = part_C(a.saraga_root, a.exclude_list, a.seed, a.max_recordings, a.allow_estimated_tonic, a.used_from)
        d.to_csv(a.out / "C_surrogate_per_recording.csv", index=False); s.to_csv(a.out / "C_surrogate_summary.csv"); print(s.round(3))
    (a.out / "config.json").write_text(json.dumps(dict(seed=a.seed, n_runs=a.n_runs, noise=NOISE), indent=2))

if __name__ == "__main__":
    main()
