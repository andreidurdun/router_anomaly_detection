#!/usr/bin/env python3
"""
length_bias_check.py  (src/tools/)  -- does a KL or KDE run flag flows because of their LENGTH?

Reads a finished run (scores.csv of anomaly_kl.py or kde_anomaly.py) and the features parquet
the run used, computes each flow's duration, and prints how often flows of each duration are
flagged. With no length bias every duration group is flagged at roughly the overall rate.

USAGE
  python src/tools/length_bias_check.py results/kde/<run> --csv data/parquet/new_data_aggregated_5min.parquet
  python src/tools/length_bias_check.py results/anomaly_kl/<run> --csv data/parquet/new_data_aggregated_5min.parquet

Read-only: writes nothing.
"""
import argparse
import os

import numpy as np
import pandas as pd

EDGES_MIN = [0, 30, 120, 480, 1440, np.inf]          # < 30 min, 30 min-2 h, 2-8 h, 8-24 h, >= 24 h
LABELS = ["< 30 min", "30 min - 2 h", "2 - 8 h", "8 - 24 h", ">= 24 h"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run folder with scores.csv")
    ap.add_argument("--csv", required=True, help="features parquet the run was made from")
    a = ap.parse_args()

    sc = pd.read_csv(os.path.join(a.run, "scores.csv"), low_memory=False)
    sc["cid"] = sc["cid"].astype(str)
    if "D_i" in sc.columns:                                   # anomaly_kl
        method, flag = "KL", sc["sig_anomaly"].astype(str).str.lower().isin(["true", "1", "1.0"])
        marked = sc["marked_anomaly"].astype(str).str.lower().isin(["true", "1", "1.0"]) \
            if "marked_anomaly" in sc.columns else None
    else:                                                     # kde_anomaly
        method, flag = "KDE", sc["anomaly"].astype(str).str.lower().isin(["true", "1", "1.0"])
        marked = None

    import pyarrow.dataset as ds
    import pyarrow as pa
    import pyarrow.compute as pc
    t = ds.dataset(a.csv, format="parquet").to_table(
        columns=["conn_id", "datetime"], filter=pc.field("conn_id").isin(pa.array(sc["cid"].unique())))
    d = t.to_pandas()
    d["datetime"] = pd.to_datetime(d["datetime"])
    g = d.groupby(d["conn_id"].astype(str))["datetime"].agg(["min", "max"])
    minutes = ((g["max"] - g["min"]).dt.total_seconds() / 60.0).rename("minutes")
    sc = sc.join(minutes, on="cid")
    ok = sc["minutes"].notna()
    if not ok.all():
        print(f"note: {int((~ok).sum())} flows of scores.csv not found in the parquet -> ignored")
    sc, flag = sc[ok], flag[ok]
    if marked is not None:
        marked = marked[ok]

    base = flag.mean()
    print(f"{method} run: {len(sc):,} flows scored, {int(flag.sum()):,} flagged ({base:.2%})")
    print(f"duration: median {sc['minutes'].median():.0f} min, p90 {sc['minutes'].quantile(.9):.0f} min, "
          f"max {sc['minutes'].max():.0f} min\n")

    def table(groups, title):
        rows = []
        for lab, idx in groups:
            f = flag[idx]
            row = {"group": lab, "flows": int(idx.sum()), "flagged": int(f.sum()),
                   "rate": f"{f.mean():.2%}" if idx.any() else "-",
                   "x overall": f"{f.mean() / base:.1f}" if idx.any() and base > 0 else "-"}
            if marked is not None:
                row["filter-marked (moved to A)"] = f"{marked[idx].mean():.1%}" if idx.any() else "-"
            rows.append(row)
        print(title)
        print(pd.DataFrame(rows).to_string(index=False), "\n")

    cut = pd.cut(sc["minutes"], EDGES_MIN, labels=LABELS, right=False)
    table([(lab, (cut == lab).to_numpy()) for lab in LABELS], "by fixed duration groups:")
    q = pd.qcut(sc["minutes"].rank(method="first"), 5, labels=False)
    qs = [(f"Q{k + 1} ({sc['minutes'][q == k].min():.0f}-{sc['minutes'][q == k].max():.0f} min)",
           (q == k).to_numpy()) for k in range(5)]
    table(qs, "by duration quintiles (equal-size groups):")
    try:
        from sklearn.metrics import roc_auc_score
        if 0 < flag.sum() < len(flag):
            auc = roc_auc_score(flag.astype(int), sc["minutes"])
            print(f"AUROC of 'duration' alone as a predictor of 'flagged': {auc:.3f} "
                  f"(0.5 = no length bias; >0.5 longer flows flagged more, <0.5 shorter ones)")
    except Exception:
        pass


if __name__ == "__main__":
    main()
