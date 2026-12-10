#!/usr/bin/env python
"""Revision (reviewer comment 3): build a blind kit for an independent second annotator.

The kit is a copy of a finished results folder whose audit_sheet.csv lists
  * an OVERLAP sample: segments annotator 1 already labelled (re-labelled blind -> inter-annotator agreement), and
  * a FRESH sample: segments nobody has labelled (-> precision estimate from annotator 2, extra labelled segments).
Rows are shuffled, and annotator 1's labels are NOT written into the kit.

    python scripts\\10_annotator_kit.py --results results_iw --labels paper_results\\main_interior_wide\\audit_labels_4way.csv ^
        paper_results\\main_interior_wide\\audit_labels_yesno.csv --out kit_annotator2
    python scripts\\06_audit_helper.py --results kit_annotator2          -> open kit_annotator2\\audit\\index.html
Give the annotator the HTML page (+ the audio is read from your local corpus) and the label definitions in docs/ANNOTATION_GUIDE.md.
"""
import argparse, shutil, sys
from pathlib import Path
import pandas as pd

def load_mapped(files, seg):
    """Read annotator-1 labels. If an audit_sheet.csv sits beside a label file (an earlier run with different segment
    numbering), map its rows onto this run's segments by (recording, kind, start time within 0.05 s)."""
    out = []
    for f in files:
        l = pd.read_csv(f)
        sh = Path(f).parent / "audit_sheet.csv"
        if sh.exists():
            sheet = pd.read_csv(sh)[["seg_id", "rec_id", "ornament", "t_start_abs"]]
            l = l.merge(sheet, on=["seg_id", "ornament"], how="left")
            new = []
            for r in l.itertuples():
                if pd.isna(r.rec_id):
                    continue
                c = seg[(seg.rec_id == r.rec_id) & (seg.ornament == r.ornament) & ((seg.t_start_abs - r.t_start_abs).abs() < 0.05)]
                if len(c):
                    new.append((int(c.seg_id.iloc[0]), r.ornament, r.label))
            l = pd.DataFrame(new, columns=["seg_id", "ornament", "label"])
        out.append(l[["seg_id", "ornament", "label"]])
    return pd.concat(out).drop_duplicates(["seg_id", "ornament"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--labels", type=Path, nargs="+", required=True, help="annotator-1 label CSV(s): seg_id,ornament,label")
    ap.add_argument("--out", type=Path, default=Path("kit_annotator2"))
    ap.add_argument("--overlap", type=int, default=20, help="per ornament kind")
    ap.add_argument("--fresh", type=int, default=40, help="per ornament kind")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    seg = pd.read_csv(a.results / "segments.csv")
    lab = load_mapped(a.labels, seg)
    lab = lab[lab.label.astype(str).str.lower() != "unsure"]
    done = set(lab.seg_id)
    parts = []
    for kind in ("glide", "osc"):
        ov = lab[lab.ornament == kind]
        ov = ov.sample(min(a.overlap, len(ov)), random_state=a.seed)
        pool = seg[(seg.ornament == kind) & ~seg.seg_id.isin(done)]
        fr = pool.sample(min(a.fresh, len(pool)), random_state=a.seed)
        parts += [seg[seg.seg_id.isin(ov.seg_id)].assign(sample="overlap"), fr.assign(sample="fresh")]
    sheet = pd.concat(parts).sample(frac=1, random_state=a.seed)
    out = sheet[["seg_id", "rec_id", "ornament", "t_start_abs", "duration"]].copy()
    out["is_true_ornament_yes_no"] = ""
    out["notes"] = ""
    a.out.mkdir(parents=True, exist_ok=True)
    for f in ("segments.csv", "segments_contours.npz", "fit_results.csv", "recordings.csv"):
        shutil.copy(a.results / f, a.out / f)
    out.to_csv(a.out / "audit_sheet.csv", index=False)
    sheet[["seg_id", "ornament", "sample"]].to_csv(a.out / "kit_key_DO_NOT_SHARE.csv", index=False)
    lab.to_csv(a.out / "annotator1_labels_mapped_DO_NOT_SHARE.csv", index=False)
    print(f"Kit written to {a.out}: {len(out)} rows ({int((sheet['sample']=='overlap').sum())} overlap, "
          f"{int((sheet['sample']=='fresh').sum())} fresh). Keep kit_key_DO_NOT_SHARE.csv away from the annotator.")

if __name__ == "__main__":
    main()
