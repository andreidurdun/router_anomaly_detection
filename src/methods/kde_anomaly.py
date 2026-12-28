#!/usr/bin/env python3
"""
kde_anomaly.py  (src/methods/)  -- standalone KDE anomaly detection with the same results and plots
as anomaly_kl, but single-sample (density-based), NOT the KL method.

Pipeline: load flows -> embed with Chronos-2 (directly, or from a cached .npz) -> PCA ->
KDE anomaly score (neg log-density; low density = anomalous) -> threshold the top fraction
-> cluster the anomalies into regions (HDBSCAN) -> write scores, regions, summary and the
anomaly_kl-style plots.

This is an INDEPENDENT detector: it never uses an A/B split or the KL contribution. A flow
is anomalous simply if it sits in a low-density region of the whole embedding.

Outputs (results/kde/<tag>/):
    scores.csv            per flow: cid, neg_log_density, anomaly (top-frac), region_id,
                          sig_anomaly, pc1, pc2, oui/router/... when present
    regions.csv           per anomaly region: size, mean score, dominant oui/service
    anomalous_flows.csv   the flagged flows with metadata
    clustering.png        embedding 2-D: all flows, anomalies coloured by region
    score_distribution.png  neg-log-density histogram with the anomaly threshold
    regions_map.png       significant regions coloured + temporal pattern panel
    validation.pdf        score distribution, embedding map, per-region overlays
    embeddings_proj.npz   projected embeddings + cid + scores (cache for re-plotting)
    run_config.json, summary.txt

USAGE
  # embed directly with Chronos-2:
  python src/methods/kde_anomaly.py --csv data/.../features.parquet --device cuda \
      --channels packet_count,fwd_mean_iat,fwd_mean_packet_size,bwd_mean_iat,bwd_mean_packet_size \
      --reg concat --pca-dim 32 --anomaly-frac 0.05

  # per device maker (OUI) and flow length, without HTTPS/QUIC (port 443) -> results/kde_oui/<run>/:
  python src/methods/kde_anomaly.py --csv data/.../features.parquet --per-oui \
      --length-groups 30,120,480,1440 --exclude-ports 443

  # reuse cached embeddings (skip Chronos):
  python src/methods/kde_anomaly.py --emb results/kde/<run>/embeddings_proj.npz --anomaly-frac 0.05
"""
import argparse
import json
import os
import time

import anomaly_kl as AK
import numpy as np
import pandas as pd


CHANNELS = "packet_count,fwd_mean_iat,fwd_mean_packet_size,bwd_mean_iat,bwd_mean_packet_size"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=None, help="features parquet (embed with Chronos-2)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--features-dir", default=None)
    ap.add_argument("--emb", default=None, help="cached embeddings_proj.npz (skip Chronos)")
    ap.add_argument("--root", default=AK.DEFAULT_ROOT)
    ap.add_argument("--bin", default="5min")
    ap.add_argument("--channels", default=CHANNELS)
    ap.add_argument("--min-bins", type=int, default=1,
                    help="keep only flows spanning >= this many bins (default 1 = no filter)")
    ap.add_argument("--min-packets", type=int, default=1,
                    help="keep only flows with >= this many packets (default 1 = no filter)")
    ap.add_argument("--min-minutes", type=float, default=0,
                    help="keep only flows lasting >= this many minutes; overrides --min-bins "
                         "and is bin-size-independent (default 0 = use --min-bins)")
    ap.add_argument("--reg", default="concat", help="REG reduction: mean|concat|<channel>|<idx>")
    ap.add_argument("--pca-dim", type=int, default=32, help="KDE needs low-D (16..64)")
    ap.add_argument("--bandwidth", default="cv",
                    help="cv (default) | rips (lookout: Rips death-diameter quantile, consistent) "
                         "| scott | silverman | float")
    ap.add_argument("--rips-gamma", type=float, default=0.98,
                    help="quantile of Rips death diameters for --bandwidth rips (default 0.98)")
    ap.add_argument("--robust-scale", action="store_true",
                    help="lookout-style robust standardization (median + robust whitening) before "
                         "PCA, instead of mean/std; more resistant to outliers")
    ap.add_argument("--leave-one-out", action="store_true", help="robust LOO scoring (slower)")
    ap.add_argument("--anomaly-frac", type=float, default=0.05,
                    help="top fraction flagged (used when --threshold frac)")
    ap.add_argument("--threshold", choices=["frac", "gpd"], default="frac",
                    help="frac: flag the top --anomaly-frac by score (always flags that fraction). "
                         "gpd: lookout-style GPD on the surprisal tail -> flags by probability, and "
                         "can flag ZERO when the data is clean.")
    ap.add_argument("--alpha", type=float, default=0.001,
                    help="GPD anomaly probability threshold for --threshold gpd (default 0.001)")
    ap.add_argument("--beta", type=float, default=0.90,
                    help="GPD tail proportion for --threshold gpd (fit to the top 1-beta; default 0.90)")
    ap.add_argument("--min-cluster", type=int, default=5, help="HDBSCAN min_cluster_size for regions")
    ap.add_argument("--max-flows", type=int, default=0)
    ap.add_argument("--embed-batch", type=int, default=64)
    ap.add_argument("--embed-cap", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-save-embeddings", action="store_true")
    ap.add_argument("--nearest-k", type=int, default=5,
                    help="how many nearest NORMAL flows to draw behind each anomaly (default 5)")
    ap.add_argument("--max-anom-plots", type=int, default=40,
                    help="cap the anomalies drawn in anomalies_vs_nearest.pdf (default 40; 0=all)")
    ap.add_argument("--length-groups", default="",
                    help="analyse flows of similar DURATION separately: edges in minutes, e.g. "
                         "30,120,480,1440 -> <30 min, 30 min-2 h, 2-8 h, 8-24 h, >=24 h. Each group gets its "
                         "own projection, density and threshold; results are combined in one run folder "
                         "with a length_group column (per-group details in group_<k>/). Needs the features "
                         "file (not --emb). Empty (default) = one analysis over all flows, as before.")
    ap.add_argument("--min-group-size", type=int, default=300,
                    help="a length group with fewer flows is merged into its neighbour (default 300)")
    ap.add_argument("--exclude-ports", default="",
                    help="leave out every flow whose source or destination port is in this list, e.g. "
                         "443 = HTTPS (TCP) and QUIC (UDP). Empty (default) = keep all flows.")
    ap.add_argument("--per-oui", action="store_true",
                    help="KDE per device maker: inside each length group (or over all flows), every OUI with "
                         ">= --min-oui-flows flows gets its own projection, density and threshold, so a flow "
                         "is compared only with flows of the same device maker (and similar duration). "
                         "Results in results/kde_oui/<run>/ with oui_group (+ length_group) columns; per-pool "
                         "details in [group_<k>/]oui_<OUI>/. Flows of smaller OUIs are not analysed.")
    ap.add_argument("--min-oui-flows", type=int, default=50,
                    help="--per-oui: minimum flows of an OUI (in a length group) to analyse it (default 50)")
    args = ap.parse_args()
    global KDE_DEVICE
    KDE_DEVICE = args.device                  # KDE scoring on the GPU when --device allows it
    channels = [c.strip() for c in args.channels.split(",") if c.strip()]
    try:
        args.exclude_ports = AK.parse_ports(args.exclude_ports)
    except ValueError as e:
        print(e); return
    reg = args.reg
    if reg not in ("mean", "concat", "target"):
        reg = channels.index(reg) if reg in channels else (int(reg) if reg.lstrip("-").isdigit() else "concat")

    # ---- get projected embeddings: from cache, or embed with Chronos-2 ----
    if args.emb and (args.length_groups or args.per_oui or args.exclude_ports):
        print("--length-groups / --per-oui / --exclude-ports need the flows: give the features file (--csv), "
              "not --emb."); return
    meta_df = None
    flows = None
    emb_raw = None
    if args.emb:
        z = np.load(args.emb, allow_pickle=True)
        cids = np.array([str(c) for c in z["cid"]]) if "cid" in z else None
        if "emb_raw" in z:                      # new cache: raw embeddings -> project fresh
            P = _project(z["emb_raw"], args.pca_dim, robust=args.robust_scale)
            _log(f"loaded {len(P):,} raw embeddings from {args.emb}; re-projected (pca={args.pca_dim}, "
                 f"whitened)")
        else:                                   # old cache: only projected P -> whiten it now
            P = z["P"] if "P" in z else (z["emb"] if "emb" in z else z["XA"])
            P = (P - P.mean(0)) / (P.std(0) + 1e-9)
            _log(f"loaded {len(P):,} projected embeddings from {args.emb} (whitened on load; old "
                 f"cache had un-whitened components)")
        if cids is None:
            cids = np.array([str(i) for i in range(len(P))])
        path = args.emb
    else:
        path = _resolve(args)
        if path is None:
            print("no features file found (give --csv or --only/--features-dir)."); return
        _log(f"features: {path}")
        _filt = (f"duration >= {args.min_minutes} min" if args.min_minutes
                 else f"span >= {args.min_bins} bins") + f" & packets >= {args.min_packets}"
        _log(f"flow filter: {_filt}")
        flows = AK.load_flows(path, channels, args.bin, args.min_bins, args.min_packets,
                              "packet_count", max_flows=args.max_flows, seed=args.seed,
                              min_minutes=args.min_minutes, exclude_ports=args.exclude_ports)
        _log(f"kept {len(flows):,} flows after filtering")
        if len(flows) < 20:
            print("too few flows after filtering."); return
        cids = np.array([f["cid"] for f in flows])
        ch = AK.Chronos(device=args.device)
        _log(f"embedding {len(flows):,} flows with Chronos-2 (reg={reg}) ...")
        emb = ch.embed([f["frame"] for f in flows], channels, args.embed_batch,
                       cap=args.embed_cap, reg_mode=reg)
        emb_raw = np.asarray(emb, np.float32)     # keep raw for cache re-projection
        meta_df = _load_meta(path, cids)
        try:
            groups = AK.length_groups(flows, args.length_groups, args.min_group_size, args.bin)
        except ValueError as e:
            print(e); return
        if args.per_oui:
            _run_per_oui(flows, groups, cids, emb_raw, meta_df, path, args, channels)
            return
        if groups is not None:
            _run_length_groups(flows, groups, cids, emb_raw, meta_df, path, args, channels)
            return
        P = _project(emb_raw, args.pca_dim, robust=args.robust_scale)
        _log(f"projected to {P.shape[1]}-D")

    out_dir = args.out_dir or _out_dir(args, path)
    os.makedirs(out_dir, exist_ok=True)
    _analyse(P, cids, flows, meta_df, emb_raw, out_dir, args, channels)


def _run_length_groups(flows, groups, cids, emb_raw, meta_df, path, args, channels):
    """--length-groups: one KDE analysis per group of similar duration (own projection, density and
    threshold) in out_dir/group_<k>/, then the tables the dashboard reads are combined at the top."""
    _log(f"length groups (min {args.min_group_size} flows each): " +
         "; ".join(f"{g['label']}: {len(g['idx']):,}" for g in groups))
    out_dir = args.out_dir or _out_dir(args, path)
    os.makedirs(out_dir, exist_ok=True)
    done, info, lines = [], [], []
    for k, g in enumerate(groups):
        sub = f"group_{k + 1}"
        idx = g["idx"]
        _log(f"===== length group {k + 1}/{len(groups)}: {g['label']} ({len(idx):,} flows) =====")
        if len(idx) < 20:
            _log(f"[{g['label']}] skipped (too few flows)")
            lines.append(f"  {g['label']}: {len(idx):,} flows -> skipped (too few)")
            continue
        gcids = cids[idx]
        gmeta = meta_df[meta_df["cid"].isin(set(gcids))] if meta_df is not None else None
        P = _project(emb_raw, args.pca_dim, robust=args.robust_scale, rows=idx)
        gdir = os.path.join(out_dir, sub)
        os.makedirs(gdir, exist_ok=True)
        n_anom = _analyse(P, gcids, [flows[i] for i in idx], gmeta, None, gdir, args, channels)   # no raw cache per group (--emb cannot be combined with groups)
        done.append((sub, g["label"]))
        info.append({"group": sub, "label": g["label"], "min_minutes": g["lo"],
                     "max_minutes": None if np.isinf(g["hi"]) else g["hi"], "n_flows": int(len(idx)),
                     "n_flagged": int(n_anom)})
        lines.append(f"  {g['label']}: {len(idx):,} flows, {int(n_anom):,} anomalies  ({sub}/)")
    if not done:
        import shutil
        shutil.rmtree(out_dir, ignore_errors=True)
        print("no length group could be analysed."); return
    AK.merge_group_outputs(out_dir, done)
    cfg = AK.write_group_config(out_dir, done, info, sums=("n_flows", "n_anomalies", "n_regions"))
    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write("KDE anomaly detection (independent, single-sample density), per length group\n")
        fh.write(f"flows: {cfg.get('n_flows', 0):,}   anomalies: {cfg.get('n_anomalies', 0):,}   "
                 f"regions: {cfg.get('n_regions', 0):,}\n")
        fh.write("length groups (each analysed separately; details in group_<k>/summary.txt):\n")
        fh.write("\n".join(lines) + "\n")
    _log(f"length groups combined -> {out_dir}")


def _oui_pools(idx, cids, meta_df, min_n):
    """--per-oui: [(OUI, flow indices)] of the device makers with >= min_n flows among `idx`, largest
    first. The OUI is normalised as in anomaly_kl_oui.py (first 3 bytes, e.g. '087C39'); a randomised
    MAC keeps its own (random) OUI, as there."""
    import anomaly_kl_oui as K                # normalize_oui (next to this file)
    if meta_df is None or "oui" not in meta_df.columns:
        return []
    o = (meta_df.drop_duplicates("cid").set_index("cid")["oui"]
         .reindex([str(c) for c in cids[idx]]).map(K.normalize_oui))
    s = pd.Series(np.asarray(idx), index=o.to_numpy())
    s = s[s.index.notna()]
    pools = [(str(k), np.sort(v.to_numpy())) for k, v in s.groupby(level=0)]
    return sorted([p for p in pools if len(p[1]) >= min_n], key=lambda p: -len(p[1]))


def _run_per_oui(flows, groups, cids, emb_raw, meta_df, path, args, channels):
    """--per-oui: one KDE analysis per (length group, OUI) pool in [group_<k>/]oui_<OUI>/; the pools of a
    length group are combined in it (oui_group column), then the length groups at the top of the run
    folder (length_group column), so the run reads like an ordinary KDE run."""
    import shutil
    out_dir = args.out_dir or _out_dir(args, path)
    os.makedirs(out_dir, exist_ok=True)
    gl = groups or [{"label": "all lengths", "lo": 0.0, "hi": np.inf, "idx": np.arange(len(cids))}]
    if groups:
        _log(f"length groups (min {args.min_group_size} flows each): " +
             "; ".join(f"{g['label']}: {len(g['idx']):,}" for g in groups))
    sums = ("n_flows", "n_anomalies", "n_regions")
    done, info, lines = [], [], []
    for k, g in enumerate(gl):
        sub = f"group_{k + 1}"
        gdir = os.path.join(out_dir, sub) if groups else out_dir
        pools = _oui_pools(g["idx"], cids, meta_df, args.min_oui_flows)
        n_small = len(g["idx"]) - sum(len(p[1]) for p in pools)
        _log(f"===== {g['label']}: {len(g['idx']):,} flows -> {len(pools)} device makers with >= "
             f"{args.min_oui_flows} flows ({n_small:,} flows of smaller ones not analysed) =====")
        done_o, info_o = [], []
        for j, (o, idx) in enumerate(pools):
            _log(f"--- [{g['label']}] OUI {o} ({j + 1}/{len(pools)}): {len(idx):,} flows ---")
            gcids = cids[idx]
            gmeta = meta_df[meta_df["cid"].isin(set(gcids))] if meta_df is not None else None
            P = _project(emb_raw, args.pca_dim, robust=args.robust_scale, rows=idx)
            odir = os.path.join(gdir, f"oui_{o}")
            os.makedirs(odir, exist_ok=True)
            n_anom = _analyse(P, gcids, [flows[i] for i in idx], gmeta, None, odir, args, channels,
                              plots=False)
            done_o.append((f"oui_{o}", o))
            info_o.append({"oui": o, "n_flows": int(len(idx)), "n_flagged": int(n_anom)})
        if not done_o:
            lines.append(f"  {g['label']}: {len(g['idx']):,} flows -> skipped (no device maker with >= "
                         f"{args.min_oui_flows} flows)")
            if groups:
                shutil.rmtree(gdir, ignore_errors=True)
            continue
        AK.merge_group_outputs(gdir, done_o, col="oui_group")
        cfg = AK.write_group_config(gdir, done_o, info_o, sums=sums,
                                    overrides={"per_oui": True, "min_oui_flows": args.min_oui_flows},
                                    key="ouis")
        n_fl, n_an = int(cfg.get("n_flows", 0)), int(cfg.get("n_anomalies", 0))
        done.append((sub, g["label"]))
        info.append({"group": sub, "label": g["label"], "min_minutes": g["lo"],
                     "max_minutes": None if np.isinf(g["hi"]) else g["hi"], "n_flows": n_fl,
                     "n_ouis": len(done_o), "n_flagged": n_an})
        lines.append(f"  {g['label']}: {n_fl:,} flows in {len(done_o)} device makers, {n_an:,} anomalies"
                     + (f"  ({sub}/)" if groups else ""))
    if not done:
        shutil.rmtree(out_dir, ignore_errors=True)
        print("no device maker could be analysed."); return
    if groups:
        AK.merge_group_outputs(out_dir, done)
        cfg = AK.write_group_config(out_dir, done, info, sums=sums,
                                    overrides={"per_oui": True, "min_oui_flows": args.min_oui_flows})
    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write("KDE anomaly detection per device maker (OUI)" + (", per length group" if groups else "") + "\n")
        fh.write(f"features: {path}\n")
        fh.write(f"flows analysed: {cfg.get('n_flows', 0):,}   anomalies: {cfg.get('n_anomalies', 0):,}   "
                 f"regions: {cfg.get('n_regions', 0):,}\n")
        fh.write("\n".join(lines) + "\n")
    _log(f"per device maker combined -> {out_dir}")


def _analyse(P, cids, flows, meta_df, emb_raw, out_dir, args, channels, plots=True):
    """KDE score -> threshold -> regions -> outputs + plots for ONE pool of flows (all flows, or one
    length group) whose projected embeddings are P. Returns the number of anomalies.
    plots=False (--per-oui, many small pools): only the tables, incl. nearest_normal.csv."""
    # ---- KDE scoring ----
    _log(f"KDE scoring (bandwidth={args.bandwidth}"
         + (", leave-one-out" if args.leave_one_out else "") + ") ...")
    scores, bw = kde_scores(P, args.bandwidth, leave_one_out=args.leave_one_out,
                                rips_gamma=args.rips_gamma)
    _log(f"bandwidth={bw:.4g}; neg-log-density median {np.median(scores):.3f}, max {scores.max():.3f}")

    # threshold: fixed fraction, or lookout GPD on the surprisal tail
    if args.threshold == "gpd":
        pvals = gpd_anomaly_prob(scores, beta=args.beta)
        anomaly = pvals < args.alpha
        thr = float(scores[anomaly].min()) if anomaly.any() else float(scores.max())
        _log(f"flagged {int(anomaly.sum())} / {len(scores)} flows (GPD, p<{args.alpha}); "
             f"GPD can flag zero on clean data")
        if not anomaly.any():
            _log(f"  -> ZERO anomalies at alpha={args.alpha}. The tail is not heavy enough at "
                 f"this threshold. Try a looser --alpha (e.g. 0.01 or 0.05), or --threshold frac.")
    else:
        k = max(1, int(round(args.anomaly_frac * len(scores))))
        thr = np.partition(scores, -k)[-k]
        anomaly = scores >= thr
        pvals = None
        _log(f"flagged {int(anomaly.sum())} / {len(scores)} flows (top {args.anomaly_frac:.0%}, thr={thr:.3f})")

    # cluster the anomalies into regions
    region = np.full(len(P), -1, dtype=int)
    aidx = np.flatnonzero(anomaly)
    if len(aidx) >= args.min_cluster:
        region[aidx] = _cluster(P[aidx], args.min_cluster)
    sig_ids = sorted(int(r) for r in set(region[aidx]) if r >= 0)
    _log(f"anomaly regions: {len(sig_ids)}")

    # ---- write results ----
    sc = pd.DataFrame({"cid": cids, "neg_log_density": scores,
                       "gpd_pvalue": (pvals if pvals is not None else np.nan), "anomaly": anomaly,
                       "region_id": region, "sig_anomaly": anomaly & (region >= 0),
                       "pc1": P[:, 0], "pc2": P[:, 1]})
    if meta_df is not None:
        sc = sc.merge(meta_df, on="cid", how="left")
    sc = sc.sort_values("neg_log_density", ascending=False)
    sc.to_csv(os.path.join(out_dir, "scores.csv"), index=False)
    sc[sc.anomaly].to_csv(os.path.join(out_dir, "anomalous_flows.csv"), index=False)
    _regions_csv(out_dir, sc, region, scores, sig_ids, meta_df)

    if not args.no_save_embeddings:
        save_kw = dict(P=P.astype(np.float32), cid=cids, scores=scores.astype(np.float32),
                       region=region)
        if emb_raw is not None:                   # only when we embedded fresh
            save_kw["emb_raw"] = emb_raw
        np.savez_compressed(os.path.join(out_dir, "embeddings_proj.npz"), **save_kw)
    _config(out_dir, args, len(P), bw, int(anomaly.sum()), len(sig_ids))

    # ---- plots (anomaly_kl style) ----
    oui_P = (meta_df.set_index("cid")["oui"].reindex([str(c) for c in cids]).to_numpy()
             if meta_df is not None and "oui" in meta_df.columns else None)
    if plots:
        _plot_clustering(out_dir, P, anomaly, region, sig_ids)
        _plot_score_dist(out_dir, scores, thr, args.anomaly_frac)
        _plot_regions_map(out_dir, P, region, sig_ids, scores, oui_P)
        _plot_validation(out_dir, P, scores, anomaly, region, sig_ids)
    if flows is not None:
        _plot_anomalies_vs_nearest(out_dir, P, scores, anomaly, flows, channels,
                                   int(args.nearest_k), int(args.max_anom_plots), draw=plots)
    _summary(out_dir, args, len(P), scores, anomaly, sig_ids, bw, sc, meta_df)
    _log(f"results -> {out_dir}")
    return int(anomaly.sum())


# --------------------------------------------------------------------------- #
def _log(m):
    AK._log(m)


def _resolve(args):
    import glob
    if args.csv:
        return args.csv
    fdir = args.features_dir or os.path.join(args.root, "data", "features")
    cand = sorted(glob.glob(os.path.join(fdir, "*.parquet")))
    if args.only:
        cand = [p for p in cand if os.path.basename(p).startswith(args.only) or args.only in os.path.basename(p)]
    return cand[0] if cand else None


def _load_meta(path, cids):
    import pyarrow.dataset as ds, pyarrow as pa, pyarrow.compute as pc
    cols = ["conn_id", "oui", "router", "protocol", "dst_port", "conn_direction", "is_iot"]
    avail = set(ds.dataset(path, format="parquet").schema.names)
    cols = [c for c in cols if c in avail]
    if "conn_id" not in cols:
        return None
    t = ds.dataset(path, format="parquet").to_table(
        columns=cols, filter=pc.field("conn_id").isin(pa.array([str(c) for c in cids])))
    d = t.to_pandas().drop_duplicates("conn_id")
    d = d.rename(columns={"conn_id": "cid"}); d["cid"] = d["cid"].astype(str)
    return d


def _cluster(X, min_cluster):
    try:
        import hdbscan
        lab = hdbscan.HDBSCAN(min_cluster_size=max(2, min_cluster)).fit_predict(X)
        if (lab < 0).all():
            lab = hdbscan.HDBSCAN(min_cluster_size=max(2, min_cluster),
                                  allow_single_cluster=True).fit_predict(X)
        return lab
    except Exception:
        from sklearn.cluster import DBSCAN
        return DBSCAN(eps=float(np.median(np.std(X, 0))) + 1e-9, min_samples=min_cluster).fit_predict(X)


def _regions_csv(out_dir, sc, region, scores, sig_ids, meta_df):
    from collections import Counter
    rows = []
    for r in sig_ids:
        m = region == r
        row = {"region_id": r, "size": int(m.sum()), "mean_neg_log_density": float(scores[m].mean())}
        if meta_df is not None and "oui" in sc.columns:
            sub = sc[sc.region_id == r]
            if sub["oui"].notna().any():
                row["dominant_oui"] = Counter(sub["oui"].dropna()).most_common(1)[0][0]
            if "dst_port" in sub and sub["dst_port"].notna().any():
                row["dominant_dst_port"] = Counter(sub["dst_port"].dropna()).most_common(1)[0][0]
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("size", ascending=False)
    df.to_csv(os.path.join(out_dir, "regions.csv"), index=False)


def _config(out_dir, args, n, bw, n_anom, n_reg):
    json.dump({"method": "KDE", "n_flows": n, "bandwidth": bw, "anomaly_frac": args.anomaly_frac,
               "n_anomalies": n_anom, "n_regions": n_reg, "reg": args.reg, "pca_dim": args.pca_dim,
               "channels": args.channels, "bin": args.bin, "min_bins": args.min_bins,
               "min_packets": args.min_packets, "min_minutes": args.min_minutes,
               "exclude_ports": list(getattr(args, "exclude_ports", []) or []),
               "leave_one_out": args.leave_one_out, "seed": args.seed},
              open(os.path.join(out_dir, "run_config.json"), "w"), indent=2)


def _out_dir(args, path):
    tag = os.path.splitext(os.path.basename(path))[0][:8]
    base = os.path.join(args.root, "results", "kde_oui" if getattr(args, "per_oui", False) else "kde")
    d = os.path.join(base, f"{tag}_reg-{args.reg}_pca{args.pca_dim}_af{int(args.anomaly_frac*100)}_seed{args.seed}")
    if getattr(args, "per_oui", False):
        d += f"_oui{args.min_oui_flows}"
    if getattr(args, "length_groups", ""):
        d += "_len"
    if getattr(args, "exclude_ports", None):
        d += "_no" + "-".join(map(str, args.exclude_ports))
    os.makedirs(base, exist_ok=True)
    run = 1
    while os.path.exists(f"{d}_run{run}"):
        run += 1
    return f"{d}_run{run}"


def _safe_bins(x, want=30):
    """Histogram bin edges valid even for constant/tiny-range data."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if x.size == 0:
        return np.array([0.0, 1.0])
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        pad = (abs(lo) * 1e-6) or 1e-6
        return np.array([lo - pad, lo + pad])
    n = int(min(want, max(1, x.size)))
    e = np.linspace(lo, hi, n + 1)
    return e if np.all(np.diff(e) > 0) else np.array([lo, hi])


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _plot_clustering(out_dir, P, anomaly, region, sig_ids):
    plt = _mpl()
    xy = P[:, :2]
    fig, ax = plt.subplots(1, 2, figsize=(15, 7))
    ax[0].scatter(xy[~anomaly, 0], xy[~anomaly, 1], s=4, c="#e4e4e4", label="normal", zorder=1)
    ax[0].scatter(xy[anomaly, 0], xy[anomaly, 1], s=14, c="#d62728",
                  label=f"anomaly (n={int(anomaly.sum())})", zorder=3)
    ax[0].set_title("KDE anomalies (low density)"); ax[0].legend(fontsize=8)
    cmap = plt.get_cmap("tab20")
    ax[1].scatter(xy[:, 0], xy[:, 1], s=4, c="#e4e4e4", zorder=1)
    for gi, r in enumerate(sig_ids):
        m = region == r
        ax[1].scatter(xy[m, 0], xy[m, 1], s=16, color=cmap(gi % 20), label=f"R{r} (n={int(m.sum())})", zorder=3)
    ax[1].set_title(f"anomaly regions ({len(sig_ids)})")
    if sig_ids:
        ax[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    for a in ax:
        a.set_xlabel("PC1"); a.set_ylabel("PC2")
    fig.suptitle("flows in the Chronos-2 embedding (PCA 2-D) -- KDE density anomalies", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "clustering.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_score_dist(out_dir, scores, thr, frac):
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(scores, bins=_safe_bins(scores, 60), color="#888", alpha=0.8)
    ax.axvline(thr, color="#d62728", ls="--", label="anomaly threshold")
    ax.set_xlabel("neg log-density (higher = rarer = more anomalous)"); ax.set_ylabel("flows")
    ax.set_title("KDE anomaly score distribution"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "score_distribution.png"), dpi=140); plt.close(fig)


def _plot_regions_map(out_dir, P, region, sig_ids, scores, oui_P):
    from collections import Counter
    plt = _mpl()
    xy = P[:, :2]
    fig, ax = plt.subplots(1, 2, figsize=(15, 7))
    insig = ~np.isin(region, sig_ids) if sig_ids else np.ones(len(xy), bool)
    cmap = plt.get_cmap("tab20")
    ax[0].scatter(xy[insig, 0], xy[insig, 1], s=4, c="#e4e4e4", zorder=1)
    for gi, r in enumerate(sig_ids):
        m = region == r
        lab = f"R{r}"
        if oui_P is not None:
            vals = [o for o in oui_P[m] if isinstance(o, str) and o]
            if vals:
                lab += f" {Counter(vals).most_common(1)[0][0]}"
        ax[0].scatter(xy[m, 0], xy[m, 1], s=16, color=cmap(gi % 20), label=f"{lab} (n={int(m.sum())})", zorder=3)
    if not sig_ids:
        ax[0].text(0.5, 0.5, "no anomaly regions\n(no anomalies, or they did not cluster)",
                   transform=ax[0].transAxes, ha="center", va="center", fontsize=10, color="#888")
    ax[0].set_title("anomaly regions"); ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2")
    if sig_ids:
        ax[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    s2 = ax[1].scatter(xy[:, 0], xy[:, 1], s=6, c=scores, cmap="viridis")
    fig.colorbar(s2, ax=ax[1], label="neg log-density")
    ax[1].set_title("density score over the embedding"); ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2")
    fig.suptitle("KDE regions map", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "regions_map.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_anomalies_vs_nearest(out_dir, P, scores, anomaly, flows, channels, k, cap, draw=True):
    """For each anomalous flow, draw its channels (red) over its k nearest NORMAL flows
    (green) in the embedding -- so you see what the anomaly does differently. Also writes
    nearest_normal.csv (anomaly cid -> nearest normal cids and distances). draw=False: only the
    csv, for every anomaly (no PDF, no cap)."""
    from sklearn.neighbors import NearestNeighbors
    import pandas as pd
    if not draw:
        a_idx, n_idx = np.flatnonzero(anomaly), np.flatnonzero(~anomaly)
        if len(a_idx) == 0 or len(n_idx) == 0:
            return
        kk = min(k, len(n_idx))
        order = a_idx[np.argsort(-scores[a_idx])]
        dist, nbr = NearestNeighbors(n_neighbors=kk).fit(P[n_idx]).kneighbors(P[order])
        pd.DataFrame([{"anomaly_cid": flows[ai]["cid"], "anomaly_score": float(scores[ai]),
                       "nearest_normal_cids": "; ".join(flows[n_idx[j]]["cid"] for j in nbr[oi]),
                       "nearest_dists": "; ".join(f"{d:.3f}" for d in dist[oi])}
                      for oi, ai in enumerate(order)]).to_csv(os.path.join(out_dir, "nearest_normal.csv"),
                                                              index=False)
        return
    plt = _mpl()
    from matplotlib.backends.backend_pdf import PdfPages
    a_idx = np.flatnonzero(anomaly)
    n_idx = np.flatnonzero(~anomaly)
    if len(a_idx) == 0 or len(n_idx) == 0:
        return
    kk = min(k, len(n_idx))
    nn = NearestNeighbors(n_neighbors=kk).fit(P[n_idx])
    # order anomalies by score (most anomalous first); cap how many we draw
    order = a_idx[np.argsort(-scores[a_idx])]
    if cap and len(order) > cap:
        order = order[:cap]
    dist, nbr = nn.kneighbors(P[order])          # nbr indexes into n_idx
    C = len(channels)
    rows = []
    # one block per anomaly = 1 row for the anomaly (red) + kk rows for its nearest
    # normals (green), each flow on its OWN axes (not overlaid). One anomaly block per page.
    with PdfPages(os.path.join(out_dir, "anomalies_vs_nearest.pdf")) as pdf:
        for oi, ai in enumerate(order):
            af = flows[ai]
            near = [n_idx[j] for j in nbr[oi]]
            nrows = 1 + len(near)
            fig, axes = plt.subplots(nrows, C, figsize=(3.3 * C, 1.6 * nrows + 0.8), squeeze=False)
            # anomaly row
            for c, chn in enumerate(channels):
                ax = axes[0][c]
                v = af["frame"][:, c]
                ax.plot(np.arange(len(v)), v, lw=1.0, color="#d62728")
                ax.tick_params(labelsize=5); ax.set_title(chn, fontsize=8)
            axes[0][0].set_ylabel(f"ANOMALY\n{af['cid']}\nscore {scores[ai]:.2f}", fontsize=6,
                                  color="#d62728")
            # one nearest-normal per row
            for r, nj in enumerate(near, start=1):
                for c in range(C):
                    ax = axes[r][c]
                    v = flows[nj]["frame"][:, c]
                    ax.plot(np.arange(len(v)), v, lw=0.9, color="#2ca02c")
                    ax.tick_params(labelsize=5)
                axes[r][0].set_ylabel(f"normal #{r}\n{flows[nj]['cid']}\nd={dist[oi][r-1]:.2f}",
                                      fontsize=6, color="#2ca02c")
            fig.suptitle(f"anomaly {af['cid']} (red) and its {len(near)} nearest NORMAL flows "
                         f"(green), each on its own axes", fontsize=10)
            fig.tight_layout(rect=[0, 0, 1, 0.97]); pdf.savefig(fig); plt.close(fig)
            rows.append({"anomaly_cid": af["cid"], "anomaly_score": float(scores[ai]),
                         "nearest_normal_cids": "; ".join(flows[nj]["cid"] for nj in near),
                         "nearest_dists": "; ".join(f"{d:.3f}" for d in dist[oi])})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "nearest_normal.csv"), index=False)
    _log(f"anomalies_vs_nearest.pdf: {len(order)} anomalies, {kk} nearest normals each "
         f"(one block per anomaly, flows drawn separately)")


def _plot_validation(out_dir, P, scores, anomaly, region, sig_ids):
    plt = _mpl()
    from matplotlib.backends.backend_pdf import PdfPages
    xy = P[:, :2]
    with PdfPages(os.path.join(out_dir, "validation.pdf")) as pdf:
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        ax[0].hist(scores[~anomaly], bins=_safe_bins(scores[~anomaly], 50), color="#ccc",
                   alpha=0.7, density=True, label="normal")
        if anomaly.any():
            ax[0].hist(scores[anomaly], bins=_safe_bins(scores[anomaly], 30), color="#d62728",
                       alpha=0.7, density=True, label=f"anomaly (n={int(anomaly.sum())})")
        else:
            ax[0].text(0.5, 0.5, "0 anomalies flagged\n(loosen --alpha or use --threshold frac)",
                       transform=ax[0].transAxes, ha="center", va="center", fontsize=10, color="#d62728")
        ax[0].set_xlabel("neg log-density"); ax[0].set_ylabel("density"); ax[0].legend(fontsize=8)
        ax[0].set_title("score: anomalies sit in the right tail")
        sc2 = ax[1].scatter(xy[:, 0], xy[:, 1], s=6, c=scores, cmap="viridis")
        fig.colorbar(sc2, ax=ax[1], label="neg log-density")
        ax[1].set_title("density over the embedding"); ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
        # per-region embedding location
        if sig_ids:
            cmap = plt.get_cmap("tab20")
            fig, ax = plt.subplots(figsize=(8, 7))
            ax.scatter(xy[:, 0], xy[:, 1], s=4, c="#e4e4e4", zorder=1)
            for gi, r in enumerate(sig_ids):
                m = region == r
                ax.scatter(xy[m, 0], xy[m, 1], s=16, color=cmap(gi % 20), label=f"R{r}", zorder=3)
            ax.legend(fontsize=7); ax.set_title("anomaly regions"); ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
            fig.tight_layout(); pdf.savefig(fig); plt.close(fig)


def _summary(out_dir, args, n, scores, anomaly, sig_ids, bw, sc, meta_df):
    lines = [f"KDE anomaly detection (independent, single-sample density)",
             f"flows: {n:,}   reg={args.reg}   pca-dim={args.pca_dim}   bandwidth={bw:.4g}"
             + ("  (leave-one-out)" if args.leave_one_out else ""),
             f"anomalies: {int(anomaly.sum())} (top {args.anomaly_frac:.0%})   regions: {len(sig_ids)}",
             f"neg-log-density: median {np.median(scores):.3f}, p99 {np.percentile(scores,99):.3f}, "
             f"max {scores.max():.3f}", ""]
    top = sc.head(15)
    lines.append("top flows by anomaly score:")
    for r in top.itertuples():
        o = f"  [{getattr(r,'oui','')}]" if "oui" in sc.columns and pd.notna(getattr(r, "oui", None)) else ""
        lines.append(f"  {r.cid}{o}: {r.neg_log_density:.3f}")
    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ==================================================================================================
# KDE DENSITY (formerly kde_density.py; also used by oui_router_anomaly.py)
# kde_density.py  (src/methods/)
#
# Kernel Density Estimation (KDE) anomaly scoring in the embedding space. Two uses:
#
#   single-sample (default): fit a KDE on all points, score each point by its negative
#     log-density -- points in low-density (rare) regions get high anomaly scores. This is
#     an independent, A/B-agnostic detector, usable as a filter alongside LOF / Isolation
#     Forest for non-circular validation.
#
#   two-sample (--reference B): fit one KDE on A and one on B and score each A-point by the
#     log density-ratio log p_A(x) - log p_B(x). High = dense in A but rare in B -- the same
#     question the KL method asks, via KDE instead of k-NN.
#
# IMPORTANT: KDE degrades badly in high dimensions (the embedding is ~768-D). Always run on
# PCA-projected embeddings (e.g. --pca-dim 16..64), never on the raw 768-D vectors, or the
# density becomes near-uniform and the scores are meaningless. The functions here take
# already-projected X; the CLI projects for you.
#
# Bandwidth: the single most important parameter. Chosen by Scott's / Silverman's rule by
# default (fast, reasonable), or by cross-validation with --bandwidth cv (slower, better).
# ==================================================================================================
# KDE on the GPU (exact, same results as sklearn up to float32 rounding) for large samples.
# kde_anomaly sets KDE_DEVICE from --device; "cpu" keeps sklearn.
KDE_DEVICE = "auto"
KDE_GPU_MIN_N = 2000


def _torch_device(n):
    """torch device for an exact KDE of n points, or None for sklearn."""
    if n < KDE_GPU_MIN_N or str(KDE_DEVICE) == "cpu":
        return None
    try:
        import torch
    except ImportError:
        return None
    forced = os.environ.get("KDE_TORCH_DEVICE")          # tests: run the torch path on the CPU
    if forced:
        return torch.device(forced)
    if str(KDE_DEVICE).startswith("cuda") and torch.cuda.is_available():
        return torch.device(KDE_DEVICE)
    return torch.device("cuda") if torch.cuda.is_available() else None


def _lse_sq_dist(Q, T, bws, dev, q_chunk=2048, t_chunk=16384):
    """For every row q of Q and every bandwidth h: log sum_j exp(-|q - T_j|^2 / (2 h^2)),
    exact (all pairs), in tiles on the device. Distances in float64, so the nearest point
    (the point itself when Q is T) is exact; the kernel terms relative to it in float32.
    Returns float64 (len(Q), len(bws))."""
    import torch
    mu = T.mean(axis=0)
    Qt = torch.as_tensor(np.asarray(Q - mu, dtype=np.float64), device=dev)
    Tt = torch.as_tensor(np.asarray(T - mu, dtype=np.float64), device=dev)
    c64 = 1.0 / (2.0 * np.asarray(bws, dtype=np.float64) ** 2)
    tn = (Tt * Tt).sum(1)
    out = np.empty((len(Q), len(bws)))
    for q0 in range(0, len(Qt), q_chunk):
        q = Qt[q0:q0 + q_chunk]
        qn = (q * q).sum(1)
        dmin = torch.full((len(q),), float("inf"), dtype=torch.float64, device=dev)
        acc = torch.zeros((len(q), len(bws)), dtype=torch.float64, device=dev)
        for t0 in range(0, len(Tt), t_chunk):
            d2 = (qn[:, None] + tn[None, t0:t0 + t_chunk]).addmm_(q, Tt[t0:t0 + t_chunk].T, alpha=-2.0)
            d2.clamp_(min=0.0)
            new_min = torch.minimum(dmin, d2.min(1).values)
            rel = (d2 - new_min[:, None]).float()               # >= 0, 0 at the nearest point
            for b in range(len(bws)):
                e = torch.exp(rel * float(-c64[b])).sum(1, dtype=torch.float64)
                acc[:, b] = acc[:, b] * torch.exp((dmin - new_min) * float(-c64[b])) + e
            dmin = new_min
        lse = torch.log(acc) - dmin[:, None] * torch.as_tensor(c64, device=dev)[None, :]
        out[q0:q0 + len(q)] = lse.cpu().numpy()
    return out


def _log_density(lse, n_train, bws, d):
    """sklearn KernelDensity(gaussian).score_samples from the log-sum-exp of the kernel."""
    bws = np.asarray(bws, dtype=np.float64)
    return lse - np.log(n_train) - 0.5 * d * np.log(2 * np.pi) - d * np.log(bws)


def _kde_scores_torch(X, bandwidth, dev):
    """kde_scores (no leave-one-out) on a torch device: the 3-fold CV bandwidth search of
    GridSearchCV(KernelDensity, cv=3) and score_samples, both exact over all pairs."""
    n, d = X.shape
    t0 = time.time()
    if bandwidth == "cv":
        base = _bandwidth(X, "scott")
        grid = np.logspace(np.log10(base / 5), np.log10(base * 5), 12)
        sizes = np.full(3, n // 3); sizes[:n % 3] += 1      # sklearn KFold(3), no shuffle
        bounds = np.concatenate([[0], np.cumsum(sizes)])
        fold_scores = []
        for k in range(3):
            te = slice(bounds[k], bounds[k + 1])
            tr = np.r_[0:bounds[k], bounds[k + 1]:n]
            lse = _lse_sq_dist(X[te], X[tr], grid, dev)
            fold_scores.append(_log_density(lse, len(tr), grid, d).sum(axis=0))
        mean = np.mean(fold_scores, axis=0)
        bw = float(grid[int(np.argmax(mean))])              # first best, like GridSearchCV
    else:
        bw = _bandwidth(X, bandwidth) if isinstance(bandwidth, str) else float(bandwidth)
    lse = _lse_sq_dist(X, X, [bw], dev)[:, 0]
    logp = _log_density(lse, n, bw, d)
    print(f"[{time.strftime('%H:%M:%S')}] KDE of {n:,} points on {dev} in {time.time() - t0:.0f}s",
          flush=True)
    return -logp, bw


def rips_death_diameters(X):
    """The finite death diameters of 0-dim Rips persistence = the edge weights of the
    Euclidean minimum spanning tree (0-dim persistent homology is single-linkage
    clustering). Returns them sorted ascending (n-1 values for n points)."""
    from scipy.spatial.distance import pdist, squareform
    from scipy.sparse.csgraph import minimum_spanning_tree
    n = len(X)
    if n < 3:
        return np.array([0.0])
    D = squareform(pdist(X))
    mst = minimum_spanning_tree(D).toarray()
    w = mst[mst > 0]
    return np.sort(w)


def rips_bandwidth(X, gamma=0.98):
    """lookout v2 bandwidth: the gamma-quantile of the Rips death diameters. Proven to give
    a consistent KDE under mild conditions, and robust to outliers (an upper quantile, not
    the largest gap)."""
    d = rips_death_diameters(X)
    bw = float(np.quantile(d, gamma))
    return bw if bw > 0 else float(np.quantile(d[d > 0], gamma)) if (d > 0).any() else 1e-6


def _bandwidth(X, rule="scott"):
    """Scott's or Silverman's rule-of-thumb bandwidth for a d-dim sample of size n."""
    n, d = X.shape
    std = np.std(X, axis=0).mean() + 1e-12
    if rule == "silverman":
        factor = (n * (d + 2) / 4.0) ** (-1.0 / (d + 4))
    else:  # scott
        factor = n ** (-1.0 / (d + 4))
    return float(std * factor)


def robust_standardize(X):
    """Robust multivariate standardization (lookout v2): center on the median and whiten
    with a robust covariance estimate, so the data has ~zero correlations and unit scale.
    Falls back to median/MAD if the robust covariance is singular. More resistant to the
    very outliers we are hunting than mean/std standardization."""
    import warnings
    import numpy.linalg as la
    X = np.asarray(X, dtype=np.float64)
    med = np.median(X, axis=0)
    Xc = X - med
    n, d = Xc.shape
    # MinCovDet is unstable when d is large relative to n (determinant may increase,
    # near-singular covariance). Use a high support fraction and a diagonal ridge, and
    # fall back to the robust median/MAD whitening if it still fails.
    try:
        from sklearn.covariance import MinCovDet
        # support_fraction >= (n+d+1)/(2n); use max(0.9, that) so the estimate is stable
        sf = max(0.9, min(0.99, (n + d + 1) / (2 * n)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")               # silence the "determinant increased" note
            cov = MinCovDet(random_state=0, support_fraction=sf).fit(Xc).covariance_
        ridge = 1e-6 * np.trace(cov) / max(d, 1)          # scale-aware ridge
        U = la.cholesky(la.inv(cov + ridge * np.eye(d))).T
        Z = Xc @ U.T
        if np.all(np.isfinite(Z)):
            return Z
    except Exception:
        pass
    # fallback: per-dimension robust scaling (median / MAD) -- always stable
    mad = np.median(np.abs(Xc), axis=0) * 1.4826 + 1e-12
    return Xc / mad


def _fit_kde(X, bandwidth="scott", cv_grid=None, rips_gamma=0.98):
    """Fit sklearn KernelDensity. bandwidth: 'scott'|'silverman'|'cv'|'rips'|float."""
    from sklearn.neighbors import KernelDensity
    if bandwidth == "rips":
        bw = rips_bandwidth(X, rips_gamma)
        return KernelDensity(kernel="gaussian", bandwidth=bw).fit(X), bw
    if bandwidth == "cv":
        from sklearn.model_selection import GridSearchCV
        base = _bandwidth(X, "scott")
        grid = cv_grid if cv_grid is not None else np.logspace(np.log10(base / 5),
                                                               np.log10(base * 5), 12)
        gs = GridSearchCV(KernelDensity(kernel="gaussian"), {"bandwidth": grid}, cv=3)
        gs.fit(X)
        return gs.best_estimator_, float(gs.best_params_["bandwidth"])
    bw = _bandwidth(X, bandwidth) if isinstance(bandwidth, str) else float(bandwidth)
    return KernelDensity(kernel="gaussian", bandwidth=bw).fit(X), bw


def kde_scores(X, bandwidth="cv", leave_one_out=False, rips_gamma=0.98):
    """Single-sample anomaly score = negative log-density. Higher = rarer = more anomalous.
    bandwidth defaults to 'cv' (cross-validated) -- rule-of-thumb bandwidths (scott/
    silverman) tend to over-smooth and miss grouped outliers. With leave_one_out=True each
    point is scored against the density of the OTHER points, so tight outlier groups cannot
    hide inside their own density (slower, O(n^2); worth it for small/medium n).
    Returns (scores, bandwidth)."""
    X = np.asarray(X, dtype=np.float64)
    if not leave_one_out and bandwidth != "rips":
        dev = _torch_device(len(X))
        if dev is not None:
            try:
                return _kde_scores_torch(X, bandwidth, dev)
            except RuntimeError as e:                         # e.g. GPU out of memory
                print(f"KDE on {dev} failed ({e}); using sklearn", flush=True)
    kde, bw = _fit_kde(X, bandwidth, rips_gamma=rips_gamma)
    if not leave_one_out:
        return -kde.score_samples(X), bw
    # leave-one-out: density of each point under a KDE of all the others
    from sklearn.neighbors import KernelDensity
    n = len(X)
    logp = np.empty(n)
    # vectorised LOO via the kernel matrix would need O(n^2) memory; do it in blocks
    for i in range(n):
        other = KernelDensity(kernel="gaussian", bandwidth=bw).fit(np.delete(X, i, axis=0))
        logp[i] = other.score_samples(X[i:i + 1])[0]
    return -logp, bw


def kde_ratio_scores(XA, XB, bandwidth="scott"):
    """Two-sample score for each A-point = log p_A(x) - log p_B(x). Higher = dense in A but
    rare in B. Returns (scores, bw_A, bw_B)."""
    XA = np.asarray(XA, dtype=np.float64); XB = np.asarray(XB, dtype=np.float64)
    kdeA, bwA = _fit_kde(XA, bandwidth)
    kdeB, bwB = _fit_kde(XB, bandwidth)
    return kdeA.score_samples(XA) - kdeB.score_samples(XA), bwA, bwB


def _project(emb, dim, robust=False, rows=None):
    """PCA to `dim`, then standardize the components. Standardizing AFTER PCA is essential
    for KDE: raw PCA components have very different variances (PC1 huge, later ones tiny),
    so a single global bandwidth would be dominated by PC1 and smear everything together
    (symptom: a huge bandwidth and near-identical scores). Whitening the components gives
    them comparable scale so the density is meaningful."""
    if not robust:      # standardize + exact PCA without copying the embeddings (can be tens of GB)
        import anomaly_kl                     # next to this file
        n = len(emb) if rows is None else len(rows)
        Xp = anomaly_kl.pca_lowmem(emb, min(dim, emb.shape[1], n), rows=rows, standardize=True)
        return (Xp - Xp.mean(0)) / (Xp.std(0) + 1e-9)
    from sklearn.decomposition import PCA
    E = np.asarray(emb if rows is None else emb[rows], dtype=np.float64)
    X = robust_standardize(E)
    d = min(dim, X.shape[1], X.shape[0])
    Xp = PCA(n_components=d, random_state=0).fit_transform(X)
    # whiten the PCA components (unit variance each) so KDE's single bandwidth is balanced
    return (Xp - Xp.mean(0)) / (Xp.std(0) + 1e-9)


def gpd_anomaly_prob(scores, beta=0.90, cap_xi_nonpositive=True):
    """lookout v2 thresholding. Fit a Generalized Pareto Distribution to the upper tail
    (largest 1-beta) of the surprisals `scores` (= -log density), then return, per point,
    the tail probability p_i = (1-beta) * P(S > s_i). Small p_i = anomalous. Unlike a fixed
    top-fraction, this can flag ZERO points when the data is clean (no heavy upper tail).
    The GPD shape xi is constrained <= 0 (the surprisals are bounded, so the limiting
    distribution is Weibull-type)."""
    from scipy.stats import genpareto
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    u = np.quantile(s, beta)                      # threshold: top (1-beta) tail
    tail = s[s > u] - u
    if len(tail) < 5:
        return np.ones(n)                         # no usable tail -> nothing anomalous
    if cap_xi_nonpositive:
        # fit with xi <= 0 by searching; genpareto.fit gives c=xi
        c, loc, scale = genpareto.fit(tail, floc=0)
        if c > 0:                                 # constrain to non-positive shape
            c = 0.0
            scale = tail.mean()
    else:
        c, loc, scale = genpareto.fit(tail, floc=0)
    p = np.ones(n)
    over = s > u
    p[over] = (1 - beta) * genpareto.sf(s[over] - u, c, loc=0, scale=scale)
    return p


if __name__ == "__main__":
    main()
