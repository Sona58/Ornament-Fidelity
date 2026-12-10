#!/usr/bin/env python
"""Inter-annotator agreement and pooled precision (reviewer comment 3).

    python scripts\\11_agreement.py --a1 annotator1_labels.csv [more.csv] --a2 audit_labels_annotator2.csv ^
        --key kit_annotator2\\kit_key_DO_NOT_SHARE.csv --out results_agreement

Labels: glides yes/no(/unsure), oscillations andolan/kampit/gamak/other(/unsure); legacy yes/no for oscillations is read
as 'andolan'/'other'. Reports, on the overlap sample: percent agreement, Cohen's kappa (binary genuine/not; for
oscillations also 4-way) with bootstrap CI; on annotator 2's fresh sample: Wilson precision; and pooled precision.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return c-h, c+h

def norm(kind, l):
    l = str(l).strip().lower()
    if kind == "osc" and l == "yes": return "andolan"
    if kind == "osc" and l == "no": return "other"
    return l

def genuine(kind, l):
    return l == "yes" if kind == "glide" else l in ("andolan", "kampit", "gamak")

def kappa_ci(x, y, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed); x, y = np.array(x), np.array(y); ks = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) > 1 or len(set(y[i])) > 1:
            ks.append(cohen_kappa_score(x[i], y[i]))
    return (float(np.quantile(ks, .025)), float(np.quantile(ks, .975))) if ks else (np.nan, np.nan)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a1", type=Path, nargs="+", required=True); ap.add_argument("--a2", type=Path, required=True)
    ap.add_argument("--key", type=Path, required=True); ap.add_argument("--out", type=Path, default=Path("results_agreement"))
    a = ap.parse_args(); a.out.mkdir(exist_ok=True, parents=True)
    l1 = pd.concat([pd.read_csv(f) for f in a.a1]).drop_duplicates(["seg_id", "ornament"])
    l2 = pd.read_csv(a.a2); key = pd.read_csv(a.key)
    for d in (l1, l2):
        d["label"] = [norm(k, l) for k, l in zip(d.ornament, d.label)]
    l2 = l2[l2.label != "unsure"].merge(key[["seg_id", "sample"]], on="seg_id", how="left")
    rows, res = [], {}
    for kind in ("glide", "osc"):
        ov = l2[(l2.ornament == kind) & (l2["sample"] == "overlap")].merge(l1[l1.ornament == kind][["seg_id", "label"]],
                                                                          on="seg_id", suffixes=("_2", "_1"))
        ov = ov[ov.label_1 != "unsure"]
        if len(ov):
            b1 = [genuine(kind, v) for v in ov.label_1]; b2 = [genuine(kind, v) for v in ov.label_2]
            r = dict(ornament=kind, n_overlap=len(ov), pct_agree_binary=float(np.mean(np.array(b1) == np.array(b2))),
                     kappa_binary=float(cohen_kappa_score(b1, b2)) if len(set(b1+b2)) > 1 else np.nan)
            r["kappa_binary_ci"] = kappa_ci(b1, b2)
            if kind == "osc":
                r["kappa_4way"] = float(cohen_kappa_score(ov.label_1, ov.label_2)); r["kappa_4way_ci"] = kappa_ci(ov.label_1, ov.label_2)
                r["pct_agree_4way"] = float(np.mean(ov.label_1 == ov.label_2))
            rows.append(r)
        fr = l2[(l2.ornament == kind) & (l2["sample"] == "fresh")]
        k, n = int(sum(genuine(kind, v) for v in fr.label)), len(fr)
        res[kind] = dict(annotator2_fresh_n=n, annotator2_fresh_genuine=k, precision=k/n if n else np.nan, wilson=wilson(k, n))
        # pooled: annotator-1 labels (all) + annotator-2 fresh
        p1 = l1[l1.ornament == kind]; p1 = p1[p1.label != "unsure"]
        K = int(sum(genuine(kind, v) for v in p1.label)) + k; N = len(p1) + n
        res[kind]["pooled_n"] = N; res[kind]["pooled_precision"] = K/N if N else np.nan; res[kind]["pooled_wilson"] = wilson(K, N)
    pd.DataFrame(rows).to_csv(a.out / "agreement.csv", index=False)
    (a.out / "precision_annotator2_and_pooled.json").write_text(json.dumps(res, indent=2))
    print(pd.DataFrame(rows).to_string(index=False)); print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
