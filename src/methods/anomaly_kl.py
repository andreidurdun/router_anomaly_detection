#!/usr/bin/env python3
"""
anomaly_kl.py  (src/methods/)

===============================================================================
Anomaly detection by LOCALISING THE RELATIVE ENTROPY between two sets of flows,
following "Explaining Dataset Differences from Local Contributions to Relative
Entropy" (WACV 2027 #2475), with Chronos-2 as the encoder instead of DINOv2.

Each flow (connection time series) is ONE unit -- the analogue of an image in
the paper. We:
  1. keep flows with >= --min-bins REAL bins and >= --min-packets packets;
  2. split them randomly into B (--ref-frac, e.g. 80%) and A (the rest, 20%);
  3. FILTER B with Chronos-2 forecast intervals: forecast packet_count (with
     mean_iat + mean_packet_size as past covariates); a flow whose holdout has
     >= --band-bins points OUTSIDE the [q_lo, q_hi] band is anomalous and is
     MOVED into A and marked as a known anomaly (ground truth for validation);
  4. EMBED every flow with Chronos-2's REG token (embed over the 3 channels,
     whole series) -> one vector per flow;
  5. project A u B to --pca-dim principal components (fitted on A u B, as in the
     paper -- this keeps the direction a sparse anomalous sub-population adds);
  6. for each flow in A, compute its LOCAL KL CONTRIBUTION D_i (count-based,
     Eq. 3 of the paper) against the density of B around it;
  7. calibrate D_i on a permutation null (relabel A u B, T times), keep the
     survivors, cluster them (HDBSCAN) into regions with a cluster-mass p-value;
  8. VALIDATE: how well D_i (and the regions) recover the flows marked anomalous
     by the interval filter -- AUROC, precision/recall at the survivor threshold.

The interval filter (step 3) provides the "ground truth"; the KL method (steps
4-7) is the method under test. Agreement between the two is the result.

With --split-type random (no filter) steps 2-3 are replaced by --n-splits random
folds (default 5): each fold in turn is A, the other folds are B, so every flow is
scored once (as anomaly_kl_oui.py --split-type random). Results per fold in
split<k>/, combined at the top of the run folder with a 'split' column.

USAGE
    python src/methods/anomaly_kl.py --only 2eadb48f --device cuda \
        --min-bins 48 --min-packets 15 --ref-frac 0.8 \
        --channels packet_count,mean_iat,mean_packet_size

KEY OPTIONS
    --only <hash>        session (name or prefix); default: first features file
    --csv <path>         explicit features parquet/csv
    --channels a,b,c     target first, then covariates (default: packet_count,
                         mean_iat,mean_packet_size). NOTE: needs these columns in
                         the features file (5-tuple aggregation has fwd_/bwd_*;
                         pass e.g. packet_count,fwd_mean_iat,fwd_mean_packet_size).
    --min-bins N         keep flows with SPAN >= N bins (continuous grid length, default 48)
    --min-packets N      keep flows with >= N packets (default 15)
    --ref-frac F         fraction of flows put in B (reference) (default 0.8)
    --holdout N          forecast horizon for the interval filter (default 24)
    --band-lo/--band-hi  Chronos quantiles of the interval (default 0.1/0.9)
    --band-bins N        a flow is anomalous if >= N holdout points fall outside
                         the band (default 1 -- a single anomalous bin)
    --pca-dim N          projection dim, fitted on A u B (default 64)
    --perms T            permutations for the null (default 20)
    --alpha A            survivor quantile is 1-A (default 0.01)
    --device auto|cuda|cpu
    --seed S             RNG seed for the split (default 0)
    --out-dir PATH       results dir (default results/anomaly_kl/<run>)

OUTPUT (results/anomaly_kl/<run>/)
    scores.csv           per flow: set (A/B), marked_anomaly, D_i, survivor,
                         region_id, projected coords omitted
    regions.csv          per region: size, score, share of divergence, p-value
    summary.txt          filter counts + validation (AUROC, precision/recall)
    validation.pdf       D_i distribution for marked vs rest, ROC, embedding 2-D
===============================================================================
"""
import argparse
import json
import math
import os
import re
import time
from collections import Counter

import numpy as np
import pandas as pd


# the project folder (ANOMALY_ROOT): two levels above this file, src/methods/<script>.py
DEFAULT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Data loading: one padded series per flow, plus real-bin / packet counts     #
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Low-memory reading of a features parquet (two passes, row group by row group) #
# --------------------------------------------------------------------------- #
def _conn_keys(col):
    """64-bit key of each conn_id of an arrow column (hash of the text; computed once per distinct id)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    d = pc.dictionary_encode(col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col)
    h = pd.util.hash_array(np.asarray(d.dictionary.to_pylist(), dtype=object))
    return h[d.indices.to_numpy(zero_copy_only=False)].view(np.int64)


def flow_stats(path, pkt_col, exclude_ports=()):
    """Pass 1: per flow (index = conn key) first/last datetime and packets, without the flows on
    --exclude-ports ports, in order of first appearance. Reads only 3-5 columns. Returns (agg, n_flows)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)
    pcols = [c for c in ("src_port", "dst_port") if c in names] if exclude_ports else []
    if exclude_ports and not pcols:
        _log(f"WARNING: the features file has no port columns -> --exclude-ports {exclude_ports} ignored")
    parts, bad = [], []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["conn_id", "datetime", pkt_col] + pcols)
        k = _conn_keys(t.column("conn_id"))
        g = pd.DataFrame({"k": k, "datetime": pd.to_datetime(t.column("datetime").to_pandas()).to_numpy(),
                          "p": t.column(pkt_col).to_numpy(zero_copy_only=False).astype(np.float64)})
        for c in pcols:
            m = np.isin(pd.to_numeric(t.column(c).to_pandas(), errors="coerce").to_numpy(), list(exclude_ports))
            if m.any():
                bad.append(np.unique(k[m]))
        gg = g.groupby("k", sort=False)
        a = gg["datetime"].agg(["min", "max"])
        a["pkts"] = gg["p"].sum()
        parts.append(a)
    if not parts:
        return pd.DataFrame(columns=["min", "max", "pkts"]), 0
    agg = pd.concat(parts)
    del parts
    if agg.index.has_duplicates:                       # a flow can span row groups
        gg = agg.groupby(level=0, sort=False)
        agg = pd.DataFrame({"min": gg["min"].min(), "max": gg["max"].max(), "pkts": gg["pkts"].sum()})
    n_all = len(agg)
    if pcols:
        badk = np.unique(np.concatenate(bad)) if bad else np.array([], np.int64)
        agg = agg[~agg.index.isin(badk)]
        _log(f"--exclude-ports {','.join(map(str, exclude_ports))}: dropped {n_all - len(agg):,} / {n_all:,} flows")
        n_all = len(agg)
    return agg, n_all


def read_flow_rows(path, cols, keys, keep_f64=()):
    """Pass 2: the rows of the flows whose conn key is in `keys`, columns `cols`, text columns as
    categories and numeric columns as float32 (except `keep_f64`). Group by conn_id with observed=True."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)
    cols = [c for c in dict.fromkeys(cols) if c in names]
    keys = np.sort(np.asarray(keys, dtype=np.int64))
    keep64 = set(keep_f64)
    tables = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=cols)
        k = _conn_keys(t.column("conn_id"))
        pos = np.searchsorted(keys, k)
        m = (pos < len(keys)) & (keys[np.minimum(pos, len(keys) - 1)] == k)
        if not m.any():
            continue
        t = t.filter(pa.array(m))
        arrs = []
        for f in t.schema:
            a = t.column(f.name)
            if pa.types.is_string(f.type) or pa.types.is_large_string(f.type):
                a = pc.dictionary_encode(pc.cast(a, pa.large_string()))   # 64-bit offsets: > 2 GB of ids
            elif pa.types.is_floating(f.type) and f.name not in keep64:
                a = pc.cast(a, pa.float32())
            elif pa.types.is_integer(f.type) and f.name not in keep64:
                a = pc.cast(a, pa.int32(), safe=False) if f.name in ("src_port", "dst_port") else \
                    (pc.cast(a, pa.int8(), safe=False) if f.name in ("is_iot", "has_ech") else a)
            arrs.append(a)
        tables.append(pa.table(arrs, names=t.column_names))
    if not tables:
        return pd.DataFrame(columns=cols)
    t = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    del tables
    t = t.unify_dictionaries()
    df = t.to_pandas(split_blocks=True, self_destruct=True)
    del t
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].cat.remove_unused_categories()
    return df


def _only_conn_keys(only_conns):
    import pyarrow as pa
    return _conn_keys(pa.array([str(x) for x in only_conns], pa.string()))


def load_flows(path, channels, bin_freq, min_bins, min_packets, pkt_col, max_flows=0, seed=0,
               only_conns=None, min_minutes=0, exclude_ports=()):
    """Return a list of dicts {cid, frame[T,C], n_real, span, n_pkts} for flows
    passing the filters (SPAN >= min_bins AND packets >= min_packets).
    FAST: eligibility is decided with a single vectorised groupby BEFORE any
    padding, so the expensive per-flow sort+reindex runs only on flows that pass
    (and only up to max_flows of them)."""
    need = list({"datetime", "conn_id", pkt_col, *channels})
    # optional metadata kept for the anomaly report (only if the file has it)
    # a parquet FILE, or a DIRECTORY of parquet parts (extractor --keep-parts)
    is_pq = os.path.isdir(path) or str(path).endswith(".parquet")
    try:
        if os.path.isdir(path):
            import pyarrow.dataset as _ds
            avail = set(_ds.dataset(path, format="parquet").schema.names)
        elif is_pq:
            import pyarrow.parquet as _pq
            avail = set(_pq.ParquetFile(path).schema_arrow.names)
        else:
            avail = set(pd.read_csv(path, nrows=0).columns)
    except Exception:
        avail = set()
    meta_cols = [c for c in ("protocol", "router", "device", "oui", "is_iot", "conn_direction",
                             "has_ech", "src_ip", "dst_ip", "src_port", "dst_port") if c in avail]
    need = list(dict.fromkeys(need + meta_cols))
    delta = pd.Timedelta(pd.tseries.frequencies.to_offset(bin_freq))
    lean = is_pq and not os.path.isdir(path)    # low-memory read: pass 1 = flow stats, pass 2 = eligible rows
    if lean:
        agg, n_groups = flow_stats(path, pkt_col, exclude_ports)
    else:
        df = pd.read_parquet(path, columns=[c for c in need if c]) if is_pq \
            else pd.read_csv(path, usecols=[c for c in need if c])
        df = drop_port_flows(df, exclude_ports)
        df["datetime"] = pd.to_datetime(df["datetime"])
        # --- cheap vectorised eligibility (no padding) ---
        g = df.groupby("conn_id", sort=False)
        agg = g["datetime"].agg(["min", "max"])
        agg["pkts"] = g[pkt_col].sum()
        n_groups = g.ngroups
    agg["span"] = ((agg["max"] - agg["min"]) / delta).astype("int64") + 1
    agg["minutes"] = (agg["max"] - agg["min"]).dt.total_seconds() / 60.0
    cond = (agg["pkts"] >= min_packets)
    if min_minutes and min_minutes > 0:
        # filter on REAL duration (bin-independent) -> identical selection at any bin size
        cond &= (agg["minutes"] >= min_minutes)
        _log(f"filtering by duration >= {min_minutes} min (bin-independent)")
    else:
        cond &= (agg["span"] >= min_bins)
    eligible = agg.index[cond]
    _log(f"eligible flows ({'dur>=' + str(min_minutes) + 'min' if min_minutes else 'span>=' + str(min_bins)}"
         f" & pkts>={min_packets}): {len(eligible)} / {n_groups}")
    del agg
    if only_conns is not None:
        before = len(eligible)
        eligible = eligible[eligible.isin(_only_conn_keys(only_conns) if lean else only_conns)]
        _log(f"restricted to --only-conns list: {len(eligible)} / {before} eligible are in the list "
             f"({len(only_conns)} ids given)")
    if max_flows and len(eligible) > max_flows:
        pick = np.random.default_rng(seed).choice(len(eligible), max_flows, replace=False)
        eligible = eligible[np.sort(pick)]
        _log(f">>> SMOKE TEST: padding only {len(eligible)} flows (--max-flows {max_flows}) <<<")
    # --- pad ONLY the eligible flows ---
    flows = []
    if lean:
        sub = read_flow_rows(path, [c for c in need if c], eligible.to_numpy(), keep_f64=(pkt_col,))
        sub["datetime"] = pd.to_datetime(sub["datetime"])
    else:
        keep = set(eligible.tolist())
        sub = df[df["conn_id"].isin(keep)]
        del df, g
    for cid, gg in sub.groupby("conn_id", sort=False, observed=True):
        gg = gg.sort_values("datetime").drop_duplicates("datetime", keep="first").set_index("datetime")
        n_real = len(gg)
        span = int((gg.index.max() - gg.index.min()) / delta) + 1
        n_pkts = float(gg[pkt_col].sum())
        full = pd.date_range(gg.index.min(), gg.index.max(), freq=bin_freq)
        frame = gg[channels].apply(pd.to_numeric, errors="coerce").reindex(full).fillna(0.0)
        meta = {}
        for c in meta_cols:
            pv = gg[c].dropna()
            meta[c] = pv.iloc[0].item() if len(pv) and hasattr(pv.iloc[0], "item") else \
                (pv.iloc[0] if len(pv) else None)
        flows.append({"cid": str(cid), "frame": frame[channels].to_numpy(dtype=np.float32),
                      "n_real": int(n_real), "span": int(span), "n_pkts": n_pkts,
                      "t0": gg.index.min(), "t1": gg.index.max(),
                      "proto": str(meta.get("protocol") or ""), "meta": meta})
    return flows


# --------------------------------------------------------------------------- #
# Chronos-2 wrapper: forecast intervals (filter B) and REG embeddings         #
# --------------------------------------------------------------------------- #
class Chronos:
    def __init__(self, device="cuda", model="amazon/chronos-2"):
        import torch
        from chronos import Chronos2Pipeline
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.dev = dev
        dt = torch.bfloat16 if dev == "cuda" else torch.float32
        last = None
        for kw in (dict(device_map=dev, torch_dtype=dt),
                   dict(device_map=dev, dtype=dt),
                   dict(device_map=dev),
                   dict()):
            try:
                self.pipe = Chronos2Pipeline.from_pretrained(model, **kw)
                break
            except TypeError as e:
                last = e
        else:
            raise RuntimeError(f"could not load Chronos-2: {last}")
        # move to device if the loader didn't
        try:
            if hasattr(self.pipe, "model"):
                self.pipe.model = self.pipe.model.to(dev)
        except Exception:
            pass
        _log(f"chronos-2 loaded on {dev}")

    def forecast_band(self, frames, channels, holdout, q_lo, q_hi, batch=256, bin_freq="5min"):
        """MULTIVARIATE: forecast ALL channels jointly over the last `holdout`
        bins (each channel is a target in one group). Return lo/med/hi of shape
        [N, holdout, C] -- one band per channel. Leakage-free: future_df has only
        timestamps, no values."""
        import pandas as pd
        C = len(channels)
        # flows without MIN_CONTEXT_BINS of history before the holdout cannot be
        # forecast: they keep NaN bands, and the caller treats them as NORMAL (score 0)
        lo = np.full((len(frames), holdout, C), np.nan, dtype=np.float32)
        md = lo.copy(); hi = lo.copy()
        ok = [i for i, fr in enumerate(frames) if fr.shape[0] - holdout >= MIN_CONTEXT_BINS]
        step = pd.Timedelta(pd.tseries.frequencies.to_offset(bin_freq))
        for s in range(0, len(ok), batch):
            chunk = ok[s:s + batch]
            hist_rows, fut_rows = [], []
            for j, i in enumerate(chunk):
                fr = frames[i]; T = fr.shape[0]
                ctx = fr[:T - holdout]
                idx = pd.date_range("2020-01-01", periods=len(ctx), freq=bin_freq)
                d = {"id": str(j), "datetime": idx}
                for ci, ch in enumerate(channels):
                    d[ch] = ctx[:, ci]
                hist_rows.append(pd.DataFrame(d))
                fidx = pd.date_range(idx[-1] + step, periods=holdout, freq=bin_freq)
                fut_rows.append(pd.DataFrame({"id": str(j), "datetime": fidx}))
            hist = pd.concat(hist_rows, ignore_index=True)
            fut = pd.concat(fut_rows, ignore_index=True)
            pred = self.pipe.predict_df(
                hist, future_df=fut, prediction_length=holdout,
                quantile_levels=[q_lo, 0.5, q_hi], id_column="id",
                timestamp_column="datetime", target=list(channels),  # ALL channels
                batch_size=512, validate_inputs=False)
            for j, i in enumerate(chunk):
                p = pred[pred["id"] == str(j)]
                for ci, ch in enumerate(channels):
                    loc, mdc, hic = _pick_quantiles(p, ch, q_lo, q_hi, holdout)
                    lo[i, :, ci] = loc; md[i, :, ci] = mdc; hi[i, :, ci] = hic
        return lo, md, hi

    def embed(self, frames, channels, batch=64, cap=0, max_batch_tokens=200000,
              reg_mode="target"):
        """Return ONE reduced vector per flow (N, d'), reducing each flow's per-channel
        REG tokens ON THE FLY (via reg_mode) so we never hold the full (N, C, d) tensor
        -- this keeps memory at the old, low level. reg_mode: 'target' (channel 0),
        'mean', 'concat', or an int channel index.
        Memory-safe batching: flows have very different lengths; a batch pads to the
        longest in it, so we form DYNAMIC batches with a token budget (long-flow
        batches hold few flows), cap series length, and free the GPU cache per batch."""
        import numpy as np
        N = len(frames)

        def prep(fr):
            a = fr if (not cap or fr.shape[0] <= cap) else fr[-cap:]
            return np.ascontiguousarray(a.T, dtype=np.float32)      # (C, T)

        def reduce_one(a):                                          # a: (C, tokens, d)
            if a.ndim == 3:
                reg = a[:, -1, :]                                   # (C, d) per-channel REG
            elif a.ndim == 2:
                reg = a[-1][None, :]
            else:
                reg = a[None, :]
            if isinstance(reg_mode, int):
                return reg[reg_mode].astype(np.float32)
            if reg_mode == "mean":
                return reg.mean(axis=0).astype(np.float32)
            if reg_mode == "concat":
                return reg.reshape(-1).astype(np.float32)
            return reg[0].astype(np.float32)                       # 'target' -> channel 0

        lens = [(cap if cap and frames[i].shape[0] > cap else frames[i].shape[0]) for i in range(N)]
        order = sorted(range(N), key=lambda i: lens[i])
        out = None                                                 # (N, d') filled in place: no list + stack copy
        i = 0
        while i < N:
            j = i; maxlen = lens[order[i]]
            while j < N and (j - i) < batch:
                cand = max(maxlen, lens[order[j]])
                if (j - i + 1) * cand > max_batch_tokens and j > i:
                    break
                maxlen = cand; j += 1
            idxs = order[i:j]
            chunk = [prep(frames[k]) for k in idxs]
            o = self.pipe.embed(chunk, batch_size=len(chunk))
            emb_list = o[0] if isinstance(o, tuple) else o
            for k, e in zip(idxs, emb_list):
                v = reduce_one(_to_np(e))                          # reduce NOW -> one vector
                if out is None:
                    out = np.empty((N, v.shape[0]), dtype=np.float32)
                out[k] = v
            del chunk, o, emb_list
            try:
                import torch; torch.cuda.empty_cache()
            except Exception:
                pass
            i = j
        return out if out is not None else np.zeros((0, 0), dtype=np.float32)   # (N, d')

    def _embed_df(self, dfb, channels):   # kept for compatibility (unused now)
        return _to_2d(self.pipe.embed_df(dfb, id_column="id", timestamp_column="datetime"))


def _to_2d(out):
    import numpy as np
    try:
        import torch
        if isinstance(out, torch.Tensor):
            out = out.detach().float().cpu().numpy()
    except Exception:
        pass
    if isinstance(out, tuple):
        out = out[0]
    out = np.asarray(out)
    if out.ndim == 3:            # [B, tokens, d] -> take REG (last) or mean
        out = out[:, -1, :]
    return out.astype(np.float32)


# --------------------------------------------------------------------------- #
# Local KL contribution (count-based, Eq. 3) + permutation null + regions     #
# --------------------------------------------------------------------------- #
def _pick_quantiles(p, ch, q_lo, q_hi, holdout):
    """Extract lo/med/hi for target `ch` from a predict_df result. Multivariate
    predict_df returns rows for ALL targets with a 'target_name' column and plain
    quantile columns ('0.1','0.5','0.9'); we must select this channel's rows.
    Falls back to prefixed columns or plain columns for other API shapes."""
    if "target_name" in p.columns:                     # multivariate long format
        pc = p[p["target_name"] == ch]
        return (pc[str(q_lo)].to_numpy()[:holdout],
                pc["0.5"].to_numpy()[:holdout],
                pc[str(q_hi)].to_numpy()[:holdout])
    cols = p.columns
    def col(q):
        for name in (f"{ch}/{q}", f"{ch}_{q}", f"{q}_{ch}", str(q)):
            if name in cols:
                return p[name].to_numpy()[:holdout]
        return p[str(q)].to_numpy()[:holdout]
    return col(q_lo), col(0.5), col(q_hi)


def _to_np(e):
    import numpy as np
    try:
        import torch
        if isinstance(e, torch.Tensor):
            e = e.detach().float().cpu().numpy()
    except Exception:
        pass
    return np.asarray(e, dtype=np.float32)


def reduce_regs(regs, mode="target"):
    """Reduce per-channel REG tokens (N, C, d) to one vector per flow (N, d').
      'target'  -> channel 0 (the target, e.g. packet_count)
      'mean'    -> mean over channels
      'concat'  -> channels concatenated (d' = C*d)
      int k     -> channel k
    All channels were given to the encoder, so even 'target' carries cross-channel
    information via group attention."""
    import numpy as np
    regs = np.asarray(regs)
    if regs.ndim == 2:            # already (N, d)
        return regs
    if isinstance(mode, int):
        return regs[:, mode, :]
    if mode == "mean":
        return regs.mean(axis=1)
    if mode == "concat":
        return regs.reshape(len(regs), -1)
    return regs[:, 0, :]          # 'target' -> channel 0


def pca_lowmem(X, dim, rows=None, standardize=False, chunk=8192):
    """Exact PCA of X (or of X[rows]) to `dim` components, without copying X: the mean and the
    covariance (D x D) are accumulated chunk by chunk, the components come from its
    eigendecomposition, and the rows are projected chunk by chunk. Memory ~ D*D + chunk*D
    instead of several copies of X (X can be ~1M flows x 6144 dims with --reg concat).
    standardize=True: each column scaled to unit variance first (as StandardScaler).
    Signs: the largest loading of each component is positive. Returns (n, dim) float32."""
    n = len(X) if rows is None else len(rows)
    D = X.shape[1]

    def get(a, b):
        return np.asarray(X[a:b] if rows is None else X[rows[a:b]], dtype=np.float32)

    mu = np.zeros(D)
    for a in range(0, n, chunk):
        mu += get(a, a + chunk).sum(0, dtype=np.float64)
    mu /= max(n, 1)
    mu32 = mu.astype(np.float32)
    C = np.zeros((D, D))
    for a in range(0, n, chunk):
        x = get(a, a + chunk) - mu32
        C += (x.T @ x).astype(np.float64)
    C /= max(n, 1)
    sd = None
    if standardize:
        sd = np.sqrt(np.clip(np.diag(C), 0, None))
        # constant columns (only float rounding left after centering) keep scale 1, as StandardScaler
        sd[sd <= 1e-5 * max(float(sd.max()), 1e-30) + 1e-12] = 1.0
        C = C / np.outer(sd, sd)
    w, V = np.linalg.eigh(C)
    V = V[:, np.argsort(w)[::-1][:dim]]
    V = V * np.where(V[np.abs(V).argmax(0), np.arange(V.shape[1])] < 0, -1.0, 1.0)
    W = (V / sd[:, None] if sd is not None else V).astype(np.float32)
    out = np.empty((n, V.shape[1]), dtype=np.float32)
    for a in range(0, n, chunk):
        out[a:a + chunk] = (get(a, a + chunk) - mu32) @ W
    return out


def project(emb, dim, rows=None):
    """PCA to `dim` components, fitted on ALL rows (A u B) -- keeps the sparse
    anomaly direction (paper Sec. 3.2/4). rows: project only these rows of emb (no copy).
    Low-memory exact PCA (pca_lowmem): with --reg concat (C*768 dims) and ~1M flows the
    embeddings alone are tens of GB, so they are never copied."""
    n = len(emb) if rows is None else len(rows)
    dim = min(dim, emb.shape[1], max(2, n - 1))
    return pca_lowmem(emb, dim, rows=rows)


def _smooth(D, XA, k=5):
    """Average each contribution with its k nearest target neighbours (paper
    Sec. 3.2): raises the region-level signal-to-noise ratio. Returns a smoothed
    copy of D."""
    if k <= 0 or len(XA) <= 1:
        return D
    from sklearn.neighbors import NearestNeighbors
    kk = min(k + 1, len(XA))
    nn = NearestNeighbors(n_neighbors=kk).fit(XA)
    idx = nn.kneighbors(XA, return_distance=False)   # includes self at col 0
    return D[idx].mean(axis=1)


def kl_contributions(XA, XB, smooth_k=0):
    """Count-based local contribution D_i for each row of XA against XB (Eq. 3).
    eps_i = max(dist to nearest A, dist to nearest B); a_i,b_i = #A,#B within eps.
    D_i = (1/n)(psi(a_i) - psi(b_i) + ln(m/(n-1))).
    If smooth_k>0, each D_i is averaged with its k nearest A-neighbours (paper
    Sec. 3.2). The permutation null must use the SAME smooth_k for calibration."""
    from scipy.special import digamma
    from sklearn.neighbors import NearestNeighbors, BallTree
    n, m = len(XA), len(XB)
    nnA = NearestNeighbors(n_neighbors=2).fit(XA)   # self + 1 -> nearest other A
    nnB = NearestNeighbors(n_neighbors=1).fit(XB)
    rhoA = nnA.kneighbors(XA)[0][:, 1]              # nearest A (excluding self)
    nuB = nnB.kneighbors(XA)[0][:, 0]              # nearest B
    eps = np.maximum(rhoA, nuB) * (1 + 1e-6)
    ba = BallTree(XA); bb = BallTree(XB)
    a = ba.query_radius(XA, r=eps, count_only=True).astype(float) - 1.0   # minus self
    b = bb.query_radius(XA, r=eps, count_only=True).astype(float)
    a = np.clip(a, 1, None); b = np.clip(b, 1, None)
    D = (digamma(a) - digamma(b) + np.log(m / max(n - 1, 1))) / n
    if smooth_k > 0:
        D = _smooth(D, XA, smooth_k)
    return D


def permutation_threshold(XA, XB, T, alpha, rng, smooth_k=0):
    """Null: relabel A u B, recompute D on the A-sized part, T times; threshold
    is the (1-alpha) quantile of pooled null contributions. Smoothing is applied
    IDENTICALLY to the null (paper Sec. 3.2) so the calibration stays valid."""
    X = np.vstack([XA, XB]); n = len(XA)
    null = []
    for _ in range(T):
        perm = rng.permutation(len(X))
        A2, B2 = X[perm[:n]], X[perm[n:]]
        null.append(kl_contributions(A2, B2, smooth_k=smooth_k))
    null = np.concatenate(null)
    return np.quantile(null, 1 - alpha), null


def _cluster_labels(X):
    """HDBSCAN labels for points X (>=5 needed), fallback to DBSCAN. -1 = noise."""
    if len(X) < 5:
        return np.zeros(len(X), dtype=int) if len(X) else np.array([], dtype=int)
    try:
        import hdbscan
        lab = hdbscan.HDBSCAN(min_cluster_size=5, metric="euclidean").fit_predict(X)
        if (lab < 0).all():
            # by default HDBSCAN never returns the whole set as ONE cluster, so a
            # single coherent anomaly group comes back as all-noise. Retry allowing a
            # single cluster. Used identically for the real data and for every
            # permutation, so the cluster-mass p-values stay calibrated.
            lab = hdbscan.HDBSCAN(min_cluster_size=5, metric="euclidean",
                                  allow_single_cluster=True).fit_predict(X)
        return lab
    except Exception:
        from sklearn.cluster import DBSCAN
        return DBSCAN(eps=np.median(np.std(X, 0)) + 1e-9, min_samples=5).fit_predict(X)


def _perm_D(X, perm, nA, smooth_k):
    return kl_contributions(X[perm[:nA]], X[perm[nA:]], smooth_k=smooth_k)


def _parallel_perm_D(X, perms, nA, smooth_k):
    """kl_contributions of each relabelling, over up to KL_JOBS processes (default: all CPUs)."""
    n_jobs = min(len(perms), int(os.environ.get("KL_JOBS", "0")) or (os.cpu_count() or 1))
    if n_jobs <= 1 or len(X) < 20000:
        return [_perm_D(X, p, nA, smooth_k) for p in perms]
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs)(delayed(_perm_D)(X, p, nA, smooth_k) for p in perms)


def permutation_null(XA, XB, T, alpha, rng, smooth_k=0):
    """One pass over T relabellings that returns BOTH calibration pieces:
      - thr: the (1-alpha) quantile of pooled null contributions (survivor threshold)
      - null_region_max: for each permutation, the largest region score s(R) formed
        under the null (using the SAME threshold+clustering) -> for cluster-mass
        p-values. Region score is the sum of (smoothed) contributions of a cluster."""
    X = np.vstack([XA, XB]); n = len(X); nA = len(XA)
    # first collect pooled null contributions to set the threshold
    perms = [rng.permutation(n) for _ in range(T)]
    # the T relabellings are independent: computed in parallel processes (same results, same order)
    ds = _parallel_perm_D(X, perms, nA, smooth_k)
    per_perm_D = list(zip(perms, ds))
    null_contribs = ds
    thr = float(np.quantile(np.concatenate(null_contribs), 1 - alpha))
    # now, with the threshold fixed, find the max region score under each permutation
    null_region_max = []
    for perm, d in per_perm_D:
        A2 = X[perm[:nA]]
        surv = d > thr
        idx = np.where(surv)[0]
        best = 0.0
        if len(idx) >= 5:
            lab = _cluster_labels(A2[idx])
            for r in set(lab.tolist()):
                if r < 0:
                    continue
                best = max(best, float(d[idx][lab == r].sum()))
        null_region_max.append(best)
    return thr, np.array(null_region_max)


def rank_regions(region, D, D_raw, dkl, null_region_max, marked=None, XA=None):
    """Build the region table: for each region (id>=0) its size, score s(R)=sum D_i,
    share of the divergence (sum of RAW contributions / D_KL), cluster-mass p-value
    from the null region maxima, silhouette (cluster tightness/separation, needs XA),
    and (if given) how many members are Method-5 marked. Sorted by score desc."""
    import pandas as pd
    T = len(null_region_max)
    # per-point silhouette over the clustered survivors (region>=0), once
    sil_by_point = None
    if XA is not None:
        clustered = region >= 0
        labs = region[clustered]
        if clustered.sum() >= 3 and np.unique(labs).size >= 2:
            try:
                from sklearn.metrics import silhouette_samples
                s = silhouette_samples(XA[clustered], labs)
                sil_by_point = np.full(len(region), np.nan)
                sil_by_point[np.where(clustered)[0]] = s
            except Exception:
                sil_by_point = None
    rows = []
    for r in sorted(set(region.tolist())):
        if r < 0:
            continue
        m = region == r
        s = float(D[m].sum())
        share = float(D_raw[m].sum() / dkl) if dkl not in (0, None) else float("nan")
        p = (1 + int(np.sum(null_region_max >= s))) / (T + 1)
        row = {"region_id": int(r), "size": int(m.sum()), "score": s,
               "share_of_divergence": share, "p_value": p}
        if sil_by_point is not None:
            row["silhouette"] = float(np.nanmean(sil_by_point[m]))
        if marked is not None:
            row["n_marked_method5"] = int(marked[m].sum())
            row["frac_marked_method5"] = float(marked[m].mean())
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["rank", "region_id", "size", "score",
                                     "share_of_divergence", "p_value", "silhouette"])
    df = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def cluster_regions(XA, D, survivors):
    """HDBSCAN on the surviving rows of A; return region_id per A-row (-1 = none)."""
    region = np.full(len(XA), -1, dtype=int)
    idx = np.where(survivors)[0]
    if len(idx) < 5:
        if len(idx) > 0:
            region[idx] = 0
        return region
    region[idx] = _cluster_labels(XA[idx])
    return region


# --------------------------------------------------------------------------- #
# Validation                                                                   #
# --------------------------------------------------------------------------- #
def validate(marked, D, survivors):
    """marked: bool array over A (interval-filter anomalies). D: contributions.
    Report AUROC of D for marked-vs-rest, and precision/recall at the survivor
    threshold."""
    from sklearn.metrics import roc_auc_score
    out = {}
    if marked.sum() > 0 and marked.sum() < len(marked):
        out["auroc"] = float(roc_auc_score(marked.astype(int), D))
    else:
        out["auroc"] = float("nan")
    tp = int((survivors & marked).sum()); fp = int((survivors & ~marked).sum())
    fn = int((~survivors & marked).sum())
    out["precision"] = tp / max(tp + fp, 1)
    out["recall"] = tp / max(tp + fn, 1)
    out["n_marked"] = int(marked.sum()); out["n_survivors"] = int(survivors.sum())
    out["tp"] = tp; out["fp"] = fp; out["fn"] = fn
    return out


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def _plot_null(out_dir, top_ps, fpr, ks_p, sig_alpha):
    """Histogram of top-region p-values under the null. Should be ~uniform; a spike
    near 0 would mean the test invents anomalies."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except Exception:
        return
    with PdfPages(os.path.join(out_dir, "null_test.pdf")) as pdf:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
        ax[0].hist(top_ps, bins=min(21, max(5, len(top_ps)//2)),
                   range=(0, 1), color="#1f77b4", alpha=0.8, edgecolor="k")
        ax[0].axvline(sig_alpha, color="#d62728", ls="--",
                      label=f"sig_alpha={sig_alpha}")
        ax[0].set_title(f"Null top-region p-values (should be uniform)\n"
                        f"FPR={fpr:.3f} (nominal {sig_alpha}), KS p={ks_p:.3f}")
        ax[0].set_xlabel("top-region p-value"); ax[0].set_ylabel("count"); ax[0].legend()
        # QQ vs uniform
        s = np.sort(top_ps); q = (np.arange(1, len(s)+1) - 0.5) / len(s)
        ax[1].plot(q, s, "o-", ms=4, color="#1f77b4")
        ax[1].plot([0, 1], [0, 1], "--", color="#bbb")
        ax[1].set_title("Q-Q plot vs uniform (on the diagonal = calibrated)")
        ax[1].set_xlabel("theoretical uniform quantile"); ax[1].set_ylabel("observed p-value")
        fig.suptitle("NULL TEST: is the region test calibrated on data with no real difference?",
                     fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.95]); pdf.savefig(fig); plt.close(fig)


def _plot_null_placeholder():
    pass


def discover(XA, XB, perms, alpha, rng, smooth_k):
    """Full KL discovery on projected sets: contributions, permutation threshold +
    cluster-mass null, survivors, regions, top region p-value. Returns a dict."""
    D = kl_contributions(XA, XB, smooth_k=smooth_k)
    thr, null_region_max = permutation_null(XA, XB, perms, alpha, rng, smooth_k=smooth_k)
    survivors = D > thr
    region = cluster_regions(XA, D, survivors)
    # score + p of each region; top region p-value (the family-wise verdict)
    top_p = 1.0; scores = []
    for r in sorted(set(region[region >= 0].tolist())):
        s = float(D[region == r].sum())
        scores.append(s)
    if scores:
        smax = max(scores)
        top_p = (1 + int(np.sum(null_region_max >= smax))) / (len(null_region_max) + 1)
    n_reg = len(scores)
    return {"D": D, "thr": thr, "survivors": survivors, "region": region,
            "n_regions": n_reg, "top_p": top_p, "null_region_max": null_region_max}


def run_null_test(embeddings, pca_dim, perms, alpha, sig_alpha, smooth_k, n_trials, seed):
    """SPECIFICITY test. Repeatedly split the SAME homogeneous pool of embeddings
    randomly into A/B (no real difference exists) and run discovery. Under a valid
    test, the top-region p-value should be UNIFORM on [0,1] and the fraction of
    trials with a 'significant' region (p<=sig_alpha) should be ~sig_alpha, not more.
    Returns (top_p_values, false_positive_rate, ks_p_uniform)."""
    rng = np.random.default_rng(seed)
    E = embeddings
    n = len(E); nA = n // 2
    top_ps = []
    for t in range(n_trials):
        perm = rng.permutation(n)
        P = project(E, pca_dim)                       # project the pooled set
        XA, XB = P[perm[:nA]], P[perm[nA:]]
        res = discover(XA, XB, perms, alpha, np.random.default_rng(seed + 100 + t), smooth_k)
        top_ps.append(res["top_p"])
        _log(f"  null trial {t+1}/{n_trials}: {res['n_regions']} regions, top-p={res['top_p']:.3f}")
    top_ps = np.array(top_ps)
    fpr = float(np.mean(top_ps <= sig_alpha))
    # KS test of uniformity of the top-region p-values
    try:
        from scipy.stats import kstest
        ks_p = float(kstest(top_ps, "uniform").pvalue)
    except Exception:
        ks_p = float("nan")
    return top_ps, fpr, ks_p


def _flow_stats(frame):
    """Aggregate per-flow statistics for distribution/density filtering (INDEPENDENT
    of the Chronos REG embedding). Per channel: mean, std, max, and fraction of bins
    with real (non-zero) data. These describe the flow's shape from the data itself."""
    import numpy as np
    fr = np.asarray(frame, dtype=np.float64)
    T, C = fr.shape
    feats = []
    for c in range(C):
        col = fr[:, c]
        active = col[np.abs(col) > 1e-9]
        feats += [float(col.mean()), float(col.std()), float(col.max()),
                  float(len(active) / max(T, 1))]
    return np.array(feats, dtype=np.float64)


def _lof_scores(feats, n_neighbors=20):
    """Local Outlier Factor anomaly score per row (higher = more anomalous). Features
    are standardised first so channels of different scales contribute comparably."""
    import numpy as np
    from sklearn.neighbors import LocalOutlierFactor
    X = np.asarray(feats, dtype=np.float64)
    mu = X.mean(0, keepdims=True); sd = X.std(0, keepdims=True) + 1e-9
    Xs = (X - mu) / sd
    k = min(n_neighbors, max(2, len(Xs) - 1))
    lof = LocalOutlierFactor(n_neighbors=k)
    lof.fit(Xs)
    # negative_outlier_factor_: more negative = more outlying -> flip sign for "score"
    return (-lof.negative_outlier_factor_).astype(np.float64)


def _filter_cache_key(args, path, channels):
    """Hash of everything that determines the Method-5 filtering result (NOT --reg,
    which only affects the embedding afterwards)."""
    import hashlib
    key = "|".join(str(x) for x in [
        os.path.abspath(path), args.bin, ",".join(channels),
        args.min_bins, args.min_packets, args.ref_frac, args.seed,
        args.holdout, args.band_lo, args.band_hi, args.norm_thr,
        getattr(args, "max_flows", 0),
        args.filter_method, getattr(args, "lof_neighbors", 20)]
        + ([args._group_key] if getattr(args, "_group_key", "") else [])     # one length group
        + ([f"no{args.exclude_ports}"] if getattr(args, "exclude_ports", None) else []))
    return hashlib.md5(key.encode()).hexdigest()


def _filter_cache_path(args, fkey):
    d = os.path.join(args.root, "results", "anomaly_kl", "_filter_cache")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{fkey}.pkl")


def _load_filter_cache(args, fkey):
    import pickle
    p = _filter_cache_path(args, fkey)
    if not os.path.exists(p):
        return None
    try:
        with open(p, "rb") as fh:
            return pickle.load(fh)
    except Exception:
        return None


def _save_filter_cache(args, fkey, setB, scores, out_per_ch_all):
    import pickle
    obj = {"score": {setB[k]["cid"]: float(scores[k]) for k in range(len(setB))},
           "out": {setB[k]["cid"]: out_per_ch_all[k] for k in range(len(setB))}}
    try:
        with open(_filter_cache_path(args, fkey), "wb") as fh:
            pickle.dump(obj, fh)
    except Exception as e:
        _log(f"(could not write filter cache: {e})")


MIN_CONTEXT_BINS = 4      # Method 5 needs some history before the forecast window


def check_holdout(args):
    """Method 5 splits every flow into context + the last --holdout bins. Flows shorter
    than holdout + MIN_CONTEXT_BINS cannot be forecast: they are treated as NORMAL by the
    filter (score 0, never marked) and stay in the analysis. Only logs what will happen;
    returns True (kept for the callers)."""
    if getattr(args, "filter_method", "method5") != "method5" or getattr(args, "split_type", "filter") == "random":
        return True
    need = args.holdout + MIN_CONTEXT_BINS
    if args.min_bins < need:
        _log(f"note: flows with {args.min_bins}..{need - 1} bins are too short for Method 5 "
             f"(--holdout {args.holdout} + {MIN_CONTEXT_BINS} context) -> treated as NORMAL by "
             f"the filter; use --holdout <= {max(1, args.min_bins - MIN_CONTEXT_BINS)} to score them all")
    return True


def parse_sig_alphas(text, perms=20):
    """Parse a list of sig-alpha thresholds ("0.01,0.05 0.1;0.2"). Use a DOT as decimal
    separator: "0,15" would silently become 0 and 15, so values outside (0, 1] are
    rejected with a clear message. Thresholds below the smallest attainable p-value
    1/(perms+1) are kept but reported, since they can never select a region."""
    import re
    vals = sorted({float(x) for x in re.split(r"[,; ]+", str(text).strip()) if x})
    bad = [v for v in vals if not 0 < v <= 1]
    if bad or not vals:
        raise ValueError(f"invalid sig-alpha thresholds {bad or text!r}: use values in (0, 1] "
                         f"with a DOT as decimal separator, e.g. --sig-alphas 0.01,0.05,0.1,0.15,0.2")
    pmin = 1.0 / (perms + 1)
    low = [v for v in vals if v < pmin]
    if low:
        _log(f"note: sig-alpha {low} < smallest attainable p {pmin:.3f} with {perms} permutations "
             f"-> always 0 regions (raise --perms to use them)")
    return vals


def parse_ports(text):
    """'443' / '443,8443' -> [443, 8443] (--exclude-ports)."""
    import re
    try:
        return sorted({int(x) for x in re.split(r"[,; ]+", str(text or "").strip()) if x})
    except ValueError:
        raise ValueError(f"invalid --exclude-ports {text!r}: give port numbers, e.g. 443")


def drop_port_flows(df, ports):
    """--exclude-ports: drop every flow (conn_id) whose source or destination port is in `ports`,
    e.g. 443 = HTTPS (TCP) and QUIC (UDP). Applied before any other filter."""
    if not ports:
        return df
    cols = [c for c in ("src_port", "dst_port") if c in df.columns]
    if not cols:
        _log(f"WARNING: the features file has no port columns -> --exclude-ports {ports} ignored")
        return df
    m = np.zeros(len(df), dtype=bool)
    for c in cols:
        m |= pd.to_numeric(df[c], errors="coerce").isin(ports).to_numpy()
    bad = pd.unique(df["conn_id"].to_numpy()[m])
    n_all = df["conn_id"].nunique()
    _log(f"--exclude-ports {','.join(map(str, ports))}: dropped {len(bad):,} / {n_all:,} flows")
    return df[~df["conn_id"].isin(set(bad))]


# --------------------------------------------------------------------------- #
# Length groups: analyse flows of similar duration separately                 #
# --------------------------------------------------------------------------- #
def _fmt_minutes(m):
    m = int(round(m))
    if m < 60:
        return f"{m} min"
    return f"{m // 60} h" + (f" {m % 60} min" if m % 60 else "")


def length_groups(flows, edges_text, min_size, bin_freq):
    """Split flows into groups of similar DURATION (span x bin, in minutes) at fixed edges
    (--length-groups, e.g. "30,120,480,1440" -> <30 min, 30 min-2 h, 2-8 h, 8-24 h, >=24 h).
    A group with fewer than min_size flows is merged into its smaller neighbour (repeated
    until every group is big enough); no flow is dropped. Returns None when grouping is off,
    else a list of dicts {label, lo, hi, idx} (lo/hi in minutes, hi = inf for the last)."""
    import re
    if not edges_text or not str(edges_text).strip():
        return None
    edges = sorted({float(x) for x in re.split(r"[,; ]+", str(edges_text).strip()) if x})
    if not edges or any(e <= 0 for e in edges):
        raise ValueError(f"invalid --length-groups {edges_text!r}: give positive minutes, e.g. 30,120,480,1440")
    bmin = pd.Timedelta(pd.tseries.frequencies.to_offset(bin_freq)).total_seconds() / 60.0
    dur = np.array([f["span"] * bmin for f in flows], dtype=float)
    which = np.searchsorted(np.array(edges), dur, side="right")
    bounds = [0.0] + edges + [np.inf]
    groups = [{"lo": bounds[k], "hi": bounds[k + 1], "idx": np.flatnonzero(which == k)}
              for k in range(len(bounds) - 1)]
    groups = [g for g in groups if len(g["idx"])]
    while len(groups) > 1 and min(len(g["idx"]) for g in groups) < min_size:
        k = int(np.argmin([len(g["idx"]) for g in groups]))
        if k == 0:
            j = 1
        elif k == len(groups) - 1:
            j = k - 1
        else:
            j = k - 1 if len(groups[k - 1]["idx"]) <= len(groups[k + 1]["idx"]) else k + 1
        a, b = sorted((k, j))
        groups[a] = {"lo": groups[a]["lo"], "hi": groups[b]["hi"],
                     "idx": np.sort(np.concatenate([groups[a]["idx"], groups[b]["idx"]]))}
        del groups[b]
    # the first group starts at the shortest flow actually in the run (e.g. "1 h – 8 h" with --min-bins 60)
    groups[0]["lo"] = max(groups[0]["lo"], float(dur[groups[0]["idx"]].min()))
    for g in groups:
        if g["lo"] <= 0 and np.isinf(g["hi"]):
            g["label"] = "all lengths"
        elif g["lo"] <= 0:
            g["label"] = f"< {_fmt_minutes(g['hi'])}"
        elif np.isinf(g["hi"]):
            g["label"] = f"≥ {_fmt_minutes(g['lo'])}"
        else:
            g["label"] = f"{_fmt_minutes(g['lo'])} – {_fmt_minutes(g['hi'])}"
    return groups


GROUP_FILES = ("scores.csv", "anomalous_flows.csv", "region_summary.csv", "nearest_reference.csv",
               "regions.csv", "nearest_normal.csv")


def merge_group_outputs(base_out, done, files=GROUP_FILES, col="length_group"):
    """Combine the per-length-group results (sub-folders of base_out) into ONE run folder, so the
    run reads like an ordinary run: each table gets a 'length_group' column (or `col`, e.g. 'split')
    and region_id is renumbered so that it stays unique across groups (-1 stays -1)."""
    offsets, off = {}, 0
    for sub, label in done:
        offsets[sub] = off
        hi = -1
        for fn in files:
            f = os.path.join(base_out, sub, fn)
            if os.path.exists(f):
                try:
                    d = pd.read_csv(f, usecols=lambda c: c == "region_id")
                    if "region_id" in d.columns and len(d):
                        hi = max(hi, int(pd.to_numeric(d["region_id"], errors="coerce").max()))
                except Exception:
                    pass
        off += hi + 1
    import shutil
    for fn in files:
        parts, first = [], None
        for sub, label in done:
            f = os.path.join(base_out, sub, fn)
            if not os.path.exists(f):
                continue
            first = first or f
            try:
                d = pd.read_csv(f, low_memory=False)
            except pd.errors.EmptyDataError:              # e.g. regions.csv of a group without regions
                continue
            if "region_id" in d.columns:
                r = pd.to_numeric(d["region_id"], errors="coerce")
                d["region_id"] = r.where(r < 0, r + offsets[sub]).astype("Int64")
            if col in d.columns:
                d = d.drop(columns=[col])
            d.insert(0, col, label)
            parts.append(d)
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(os.path.join(base_out, fn), index=False)
        elif first:                                         # every group's file is empty: keep one
            shutil.copyfile(first, os.path.join(base_out, fn))     # (same as an ungrouped run)


def write_group_config(base_out, done, groups_info, sums=(), overrides=None, key="length_groups"):
    """Top-level run_config.json of a length-grouped run: the first group's settings, the counts in
    `sums` added over the groups, and one entry per group in 'length_groups' (or `key`)."""
    import json
    cfg = {}
    for sub, _ in done:
        f = os.path.join(base_out, sub, "run_config.json")
        if os.path.exists(f):
            with open(f) as fh:
                c = json.load(fh)
            if not cfg:
                cfg = dict(c)
                for k in sums:
                    cfg[k] = 0
            for k in sums:
                try:
                    cfg[k] += int(c.get(k) or 0)
                except (TypeError, ValueError):
                    pass
    cfg = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    cfg.update(overrides or {})
    cfg["out_dir"] = base_out
    cfg[key] = groups_info
    with open(os.path.join(base_out, "run_config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2, default=str)
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--features-dir", default=None)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--bin", default="5min",
                    help="bin size of the features file (must match the extractor: 5min or 1min)")
    ap.add_argument("--channels", default="packet_count,mean_iat,mean_packet_size")
    ap.add_argument("--min-bins", type=int, default=48,
                    help="minimum span in BINS (depends on bin size; use --min-minutes for a "
                         "bin-independent duration filter)")
    ap.add_argument("--min-minutes", type=float, default=0,
                    help="minimum flow duration in MINUTES; overrides --min-bins and selects the "
                         "same flows at any bin size (e.g. --min-minutes 60)")
    ap.add_argument("--only-conns", default=None,
                    help="CSV with a conn_id column: analyse ONLY these connections (intersected "
                         "with the other filters). Use the same file for two runs to compare them "
                         "on exactly the same flows.")
    ap.add_argument("--min-packets", type=int, default=10)
    ap.add_argument("--ref-frac", type=float, default=0.7)
    ap.add_argument("--holdout", type=int, default=24)
    ap.add_argument("--band-lo", type=float, default=0.1)
    ap.add_argument("--band-hi", type=float, default=0.9)
    ap.add_argument("--anomaly-frac", type=float, default=0.1,
                    help="fraction of B marked anomalous = the top-scoring flows by the "
                         "continuous Method-5 score (default 0.10). B keeps the rest, so B "
                         "stays large by construction. Flows with score 0 are never marked.")
    ap.add_argument("--filter-method", choices=["method5", "lof"], default="method5",
                    help="how B's anomalies (ground truth) are chosen: 'method5' (Chronos "
                         "forecast intervals, default) or 'lof' (Local Outlier Factor on "
                         "per-flow aggregate statistics -- density-based, independent of the "
                         "REG embedding, and much faster).")
    ap.add_argument("--split-type", choices=["filter", "random"], default="filter",
                    help="'filter' (default): one random A/B split (--ref-frac) and the flows marked by "
                         "--filter-method are moved to A. 'random': NO filter -- the flows are split into "
                         "--n-splits random folds and the analysis runs once per fold (fold = A, the other "
                         "folds = B), as anomaly_kl_oui.py --split-type random. Every flow is in A exactly "
                         "once, so the folds together score every flow; per-fold details in split<k>/, "
                         "combined at the top of the run folder with a 'split' column. Chronos is used "
                         "only for the embedding.")
    ap.add_argument("--n-splits", type=int, default=5,
                    help="number of folds for --split-type random (default 5)")
    ap.add_argument("--lof-neighbors", type=int, default=20,
                    help="k for LOF (--filter-method lof); default 20")
    ap.add_argument("--band-bins", type=int, default=1, help="(unused with score mode; kept for compat)")
    ap.add_argument("--norm-thr", type=float, default=0.1,
                    help="Method 5 normalized-distance threshold: a bin counts only if "
                         "|truth-median|/y_range > this AND truth is outside the band (default 0.1)")
    ap.add_argument("--pca-dim", type=int, default=64)
    ap.add_argument("--perms", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--sig-alpha", type=float, default=0.05,
                    help="a region is SIGNIFICANT (KL's final anomaly call) if its "
                         "cluster-mass p-value <= this (default 0.05). Metrics and the "
                         "clustering plot use significant regions.")
    ap.add_argument("--smooth-k", type=int, default=5,
                    help="average each contribution with its k nearest A-neighbours "
                         "(paper Sec. 3.2; raises region signal-to-noise). 0 = off. "
                         "The permutation null is smoothed identically.")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-flows", type=int, default=0,
                    help="SMOKE TEST: use at most N flows (0 = all). A random subset is "
                         "taken BEFORE the split, so the whole pipeline runs on N flows -- "
                         "use e.g. 400 to validate the run in seconds instead of the full set.")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--reg", default="target",
                    help="flow embedding = which channel's REG token (all channels are "
                         "given to the encoder, so group attention links them): "
                         "'target' (channel 0, default) or a CHANNEL NAME / int index "
                         "to pick the target channel [METHOD 1], "
                         "'concat' (all channels' REG concatenated) [METHOD 2], "
                         "'mean' (average of channels' REG) [METHOD 3].")
    ap.add_argument("--null-test", action="store_true",
                    help="SPECIFICITY test: split the SAME pool randomly A/B (no real "
                         "difference) --null-trials times and report the false-positive "
                         "rate and p-value uniformity. Does NOT run the normal pipeline.")
    ap.add_argument("--null-trials", type=int, default=39,
                    help="number of random A/B splits for the null test (default 39)")
    ap.add_argument("--embed-batch", type=int, default=64,
                    help="flows per Chronos embed call (default 64; lower if embedding OOMs). "
                         "Flows are length-sorted so each batch pads to a similar length.")
    ap.add_argument("--embed-cap", type=int, default=0,
                    help="cap each series to its LAST N bins before embedding (0 = whole "
                         "series). Use e.g. 1024 if a few very long flows cause embed OOM.")
    ap.add_argument("--sig-alphas", "--sweep-sig-alphas", dest="sweep_sig_alphas",
                    default="0.01,0.025,0.05,0.1,0.15,0.2",
                    help="sig-alpha thresholds for the sweep plot written by the report "
                         "(sweep_sigalpha.png); reuses this run's regions, no extra embedding")
    ap.add_argument("--raw-logs-dir", default=None,
                    help="folder with the raw router logs (one sub-folder per router): the case "
                         "files then include raw packet excerpts of each region's flows")
    ap.add_argument("--case-flows", type=int, default=3, help="flows per case with a packet excerpt")
    ap.add_argument("--case-packets", type=int, default=40, help="packets per excerpt")
    ap.add_argument("--no-case-files", action="store_true", help="skip the per-region case files")
    ap.add_argument("--max-flows-per-region", type=int, default=0,
                    help="cap the flows drawn in each region PDF (0 = ALL flows, default); "
                         "when capped, the highest-D_i flows are kept")
    ap.add_argument("--review-n", type=int, default=30,
                    help="size of each half of the blinded review sample (flagged + normal)")
    ap.add_argument("--no-region-pdfs", action="store_true",
                    help="skip the per-region PDFs (fastest; CSVs + map are still written)")
    ap.add_argument("--no-save-embeddings", action="store_true",
                    help="do not write embeddings_proj.npz")
    ap.add_argument("--no-filter-cache", action="store_true",
                    help="recompute the Method-5 filtering (Chronos forecast) even if a "
                         "cached result exists for these filtering params. By default the "
                         "filtering result is cached and reused across --reg variants.")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--length-groups", default="",
                    help="analyse flows of similar DURATION separately: edges in minutes, e.g. "
                         "30,120,480,1440 -> <30 min, 30 min-2 h, 2-8 h, 8-24 h, >=24 h. Each group gets "
                         "its own A/B split, filter, projection and test; results are combined in one run "
                         "folder with a length_group column (per-group details in group_<k>/). "
                         "Empty (default) = one analysis over all flows, as before.")
    ap.add_argument("--min-group-size", type=int, default=300,
                    help="a length group with fewer flows is merged into its neighbour (default 300)")
    ap.add_argument("--exclude-ports", default="",
                    help="leave out every flow whose source or destination port is in this list, e.g. "
                         "443 = HTTPS (TCP) and QUIC (UDP). Empty (default) = keep all flows.")
    ap.add_argument("--short-group-filter", choices=["lof", "method5"], default="lof",
                    help="filter for a length group whose median flow is too short for Method 5 "
                         "(< holdout + %d bins, so the forecast filter could mark nothing): 'lof' "
                         "(default) or 'method5' (keep it anyway)" % MIN_CONTEXT_BINS)
    args = ap.parse_args()
    channels = [c.strip() for c in args.channels.split(",") if c.strip()]
    try:
        args.sweep_sig_alphas = parse_sig_alphas(args.sweep_sig_alphas, args.perms)
        args.exclude_ports = parse_ports(args.exclude_ports)
        if not check_holdout(args):
            return
    except ValueError as e:
        print(e); return
    # --reg can be: 'target'/'mean'/'concat', an integer index, or a CHANNEL NAME.
    if str(args.reg).lstrip("-").isdigit():
        args.reg = int(args.reg)                          # channel index
    elif args.reg in channels:
        args.reg = channels.index(args.reg)              # channel name -> index
        _log(f"--reg resolved to channel index {args.reg} ({channels[args.reg]})")
    elif args.reg not in ("target", "mean", "concat"):
        print(f"--reg '{args.reg}' is not target/mean/concat, an index, or one of "
              f"{channels}"); return

    pkt_col = "packet_count"
    import glob
    if args.csv:
        path = args.csv
    else:
        fdir = args.features_dir or os.path.join(args.root, "data", "features")
        files = glob.glob(os.path.join(fdir, "*.parquet"))
        parts_here = glob.glob(os.path.join(fdir, "[0-9][0-9][0-9][0-9][0-9][0-9].parquet"))
        if parts_here and len(parts_here) == len(files):
            cand = [fdir]          # --features-dir IS a directory of parts: read all of them
        else:
            cand = sorted(files)
            # directories of parquet parts (new_data_feature_extractor.py --keep-parts)
            cand += sorted(d for d in glob.glob(os.path.join(fdir, "*.parts")) if os.path.isdir(d))
        if args.only:
            cand = [p for p in cand if os.path.basename(p).startswith(args.only)
                    or args.only in os.path.basename(p)]
        if not cand:
            print(f"no features file found in {fdir}"); return
        path = cand[0]
    _log(f"features: {path}")
    _log(f"channels: {channels}  (target={channels[0]}, covariates={channels[1:]})")

    only_conns = None
    if getattr(args, "only_conns", None):
        oc = pd.read_csv(args.only_conns)
        col = "conn_id" if "conn_id" in oc.columns else oc.columns[0]
        only_conns = pd.Index(oc[col].astype(str).unique())
        _log(f"--only-conns: {len(only_conns)} conn_ids from {args.only_conns}")
    flows = load_flows(path, channels, args.bin, args.min_bins, args.min_packets, pkt_col,
                       max_flows=args.max_flows, seed=args.seed,
                       only_conns=only_conns, min_minutes=args.min_minutes,
                       exclude_ports=args.exclude_ports)
    _kept_by = (f"duration >= {args.min_minutes} min" if args.min_minutes else
                f"span >= {args.min_bins} bins") + f" & >= {args.min_packets} pkts"
    _log(f"kept {len(flows)} flows ({_kept_by})")
    if len(flows) < 20:
        print("too few flows for a meaningful run."); return

    try:
        groups = None if args.null_test else length_groups(flows, args.length_groups,
                                                           args.min_group_size, args.bin)
    except ValueError as e:
        print(e); return
    if groups is None:
        _run_pool(flows, args, channels, path)
        return
    run_length_groups(flows, groups, args, channels, path)


def run_length_groups(flows, groups, args, channels, path):
    """--length-groups: one full analysis per group of similar duration, in base_out/group_<k>/,
    then the tables the dashboard reads are combined at the top of base_out."""
    import copy
    import shutil
    _log(f"length groups (min {args.min_group_size} flows each): " +
         "; ".join(f"{g['label']}: {len(g['idx']):,}" for g in groups))
    base_out = _make_out_dir(args, path, flows, channels)
    ch = Chronos(device=args.device)
    need = args.holdout + MIN_CONTEXT_BINS
    done, info, lines = [], [], []
    for k, g in enumerate(groups):
        sub = f"group_{k + 1}"
        gflows = [flows[i] for i in g["idx"]]
        gargs = copy.copy(args)
        gargs._group_key = f"{g['label']}|{len(gflows)}"
        med_span = float(np.median([f["span"] for f in gflows]))
        if (args.split_type == "filter" and args.filter_method == "method5"
                and args.short_group_filter == "lof" and med_span < need):
            gargs.filter_method = "lof"
            _log(f"[{g['label']}] median flow is {med_span:g} bins < {need} needed by Method 5 -> LOF filter")
        _log(f"===== length group {k + 1}/{len(groups)}: {g['label']} ({len(gflows):,} flows) =====")
        ok = len(gflows) >= 20 and _run_pool(gflows, gargs, channels, path, ch=ch,
                                              out_dir=os.path.join(base_out, sub)) is not None
        if not ok:
            _log(f"[{g['label']}] skipped (too few flows for a meaningful run)")
            shutil.rmtree(os.path.join(base_out, sub), ignore_errors=True)
            lines.append(f"  {g['label']}: {len(gflows):,} flows -> skipped (too few)")
            continue
        done.append((sub, g["label"]))
        n_sig = 0
        fa = os.path.join(base_out, sub, "anomalous_flows.csv")
        if os.path.exists(fa):
            n_sig = len(pd.read_csv(fa, usecols=[0]))
        info.append({"group": sub, "label": g["label"], "min_minutes": g["lo"],
                     "max_minutes": None if np.isinf(g["hi"]) else g["hi"], "n_flows": len(gflows),
                     "filter_method": _filter_name(gargs), "n_flagged": n_sig})
        lines.append(f"  {g['label']}: {len(gflows):,} flows, {_filter_name(gargs)}, "
                     f"{n_sig:,} flows in significant regions  ({sub}/)")
    if not done:
        shutil.rmtree(base_out, ignore_errors=True)
        print("no length group could be analysed."); return
    merge_group_outputs(base_out, done)
    write_group_config(base_out, done, info,
                       sums=("n_A", "n_B", "n_regions", "n_significant_regions")
                       + (("n_flows",) if args.split_type == "random" else ()),
                       overrides={"filter_method": args.filter_method})       # per group: in length_groups
    with open(os.path.join(base_out, "summary.txt"), "w") as fh:
        fh.write(f"features: {path}\nchannels: {channels}\n")
        fh.write(f"kept flows: {len(flows)}\n")
        fh.write("length groups (each analysed separately; details in group_<k>/summary.txt):\n")
        fh.write("\n".join(lines) + "\n")
    _log(f"length groups combined -> {base_out}")


def _run_pool(flows, args, channels, path, ch=None, out_dir=None):
    """Split -> filter -> embed -> KL analysis of ONE pool of flows (all flows, or one length
    group). Returns the results folder, or None if the pool is too small."""
    if getattr(args, "split_type", "filter") == "random" and not args.null_test:
        return _run_pool_kfold(flows, args, channels, path, ch=ch, out_dir=out_dir)
    # 80/20 split
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(flows))
    nB = int(round(args.ref_frac * len(flows)))
    idxB = set(order[:nB].tolist()); 
    setB = [flows[i] for i in range(len(flows)) if i in idxB]
    setA = [flows[i] for i in range(len(flows)) if i not in idxB]
    _log(f"split: B(ref)={len(setB)}  A(target)={len(setA)}")

    # Chronos is always needed for the REG embedding (step after filtering), so load
    # it once here regardless of the filter method.
    ch = ch or Chronos(device=args.device)

    # ---- filter B: choose anomalies in B (moved to A) via --filter-method ----
    # The filter is the INDEPENDENT ground truth, so it must NOT use the Chronos REG
    # embedding (that is what the KL method uses -> would be circular). Both methods
    # here work from the data itself.
    band_by_cid = {}
    fkey = _filter_cache_key(args, path, channels)
    cache = _load_filter_cache(args, fkey) if not args.no_filter_cache else None
    if cache is not None:
        _log(f"filtering: CACHE HIT ({fkey[:12]}) -> skipping recompute")
        scores = np.array([cache["score"].get(f["cid"], 0.0) for f in setB], dtype=np.float64)
        out_per_ch_all = [cache["out"].get(f["cid"], [0] * len(channels)) for f in setB]
    elif args.filter_method == "lof":
        # LOF on AGGREGATE per-flow statistics (independent of the REG embedding).
        _log("filtering B with LOF on per-flow statistics ...")
        feats = np.vstack([_flow_stats(f["frame"]) for f in setB])     # (NB, n_stats)
        scores = _lof_scores(feats, n_neighbors=args.lof_neighbors)
        out_per_ch_all = [[0] * len(channels) for _ in setB]           # n/a for LOF
        if not args.no_filter_cache:
            _save_filter_cache(args, fkey, setB, scores, out_per_ch_all)
    else:
        # METHOD 5: Chronos forecast-interval filter (ch already loaded above).
        _log("filtering B with Chronos intervals (Method 5) ...")
        framesB = [f["frame"] for f in setB]
        lo, med, hi = ch.forecast_band(framesB, channels, args.holdout,
                                       args.band_lo, args.band_hi, args.batch_size, bin_freq=args.bin)
        scores = np.zeros(len(setB), dtype=np.float64)
        out_per_ch_all = []
        CONST_EPS = 1e-6
        n_short = 0
        for k, f in enumerate(setB):
            fr = f["frame"]; T = fr.shape[0]
            if np.isnan(med[k]).all():                    # too short to forecast -> normal
                n_short += 1
                out_per_ch_all.append([0] * len(channels))
                continue
            actual = fr[T - args.holdout:, :]
            yr = fr.max(axis=0) - fr.min(axis=0)
            const_ch = np.zeros(fr.shape[1], dtype=bool)
            for ci in range(fr.shape[1]):
                nz = fr[:, ci][np.abs(fr[:, ci]) > CONST_EPS]
                if nz.size == 0 or (nz.max() - nz.min()) <= CONST_EPS:
                    const_ch[ci] = True
            diff = np.abs(actual - med[k])
            norm = diff / (yr[None, :] + 1e-5)
            m0 = (actual > hi[k] + 1e-2) | (actual < lo[k] - 1e-2)
            valid = m0 & (diff >= 1e-2) & (~const_ch[None, :])
            excess = np.where(valid, np.maximum(0.0, norm - args.norm_thr), 0.0)
            scores[k] = float(excess.sum())
            out_per_ch_all.append((valid & (norm > args.norm_thr)).sum(axis=0).tolist())
            band_by_cid[f["cid"]] = (lo[k], med[k], hi[k])
        if n_short:
            _log(f"Method 5: {n_short:,}/{len(setB):,} flows of B are shorter than "
                 f"holdout+{MIN_CONTEXT_BINS} = {args.holdout + MIN_CONTEXT_BINS} bins -> "
                 f"cannot be forecast, treated as NORMAL (never marked)")
        if not args.no_filter_cache:
            _save_filter_cache(args, fkey, setB, scores, out_per_ch_all)
            _log(f"filtering: cached result ({fkey[:12]})")

    # mark the top --anomaly-frac by score as anomalies (moved to A); rest stay in B.
    n_mark = int(round(args.anomaly_frac * len(setB)))
    order = np.argsort(-scores)
    mark_idx = set(int(i) for i in order[:n_mark] if scores[i] > 0)

    keepB, movedA = [], []
    for k, f in enumerate(setB):
        rec = dict(f)
        rec["anom_score"] = float(scores[k])
        rec["out_per_ch"] = out_per_ch_all[k]
        if k in mark_idx:
            rec["marked"] = True
            if f["cid"] in band_by_cid:
                rec["band"] = band_by_cid[f["cid"]]        # only present when not cached
            movedA.append(rec)
        else:
            rec["marked"] = False
            keepB.append(rec)
    for f in setA:
        f["marked"] = False
        f["anom_score"] = float("nan")
        f["out_per_ch"] = [0] * len(channels)
    A = setA + movedA
    B = keepB
    _log(f"anomaly score: marked top {args.anomaly_frac:.0%} = {len(movedA)} flows "
         f"(score>0); B now {len(B)}, A now {len(A)} ({sum(f['marked'] for f in A)} marked)")
    if scores.max() > 0:
        _log(f"  score range: max {scores.max():.3g}, "
             f"median(nonzero) {np.median(scores[scores>0]):.3g}, "
             f"zeros {int((scores==0).sum())}/{len(scores)}")
    if len(B) < 10 or len(A) < 10:
        print("after filtering, a set is too small."); return None

    # ---- embed everything: ONE reduced vector per flow (memory-safe) ----
    _log(f"embedding flows (reg={_reg_tag(args.reg, channels)}) ...")
    embA = ch.embed([f["frame"] for f in A], channels, args.embed_batch,
                    cap=args.embed_cap, reg_mode=args.reg)          # (NA, d')
    embB = ch.embed([f["frame"] for f in B], channels, args.embed_batch,
                    cap=args.embed_cap, reg_mode=args.reg)          # (NB, d')
    _log(f"embeddings: A {embA.shape}  B {embB.shape}")

    # ---- NULL TEST (specificity): homogeneous pool, random A/B, no real difference ----
    if args.null_test:
        _log(f">>> NULL TEST (reg={_reg_tag(args.reg, channels)}): {args.null_trials} random "
             f"A/B splits of the pooled {len(embA)+len(embB)} flows (no real difference) <<<")
        pool = np.vstack([embA, embB])
        top_ps, fpr, ks_p = run_null_test(
            pool, args.pca_dim, args.perms, args.alpha, args.sig_alpha,
            args.smooth_k, args.null_trials, args.seed)
        _log(f"NULL RESULT: false-positive rate = {fpr:.3f} "
             f"(nominal {args.sig_alpha}); {int(np.sum(top_ps<=args.sig_alpha))}/{args.null_trials} "
             f"trials 'significant'")
        _log(f"  p-value uniformity (KS test): p={ks_p:.3f} "
             f"({'uniform -> well calibrated' if ks_p>0.05 else 'NOT uniform -> miscalibrated'})")
        # write a small report + histogram
        _fn = os.path.splitext(os.path.basename(path))[0]
        _tag = ("host_" + _fn[len("host_"):][:4]) if _fn.startswith("host_") else _fn[:4]
        nd = args.out_dir or os.path.join(args.root, "results", "anomaly_kl",
                                          f"{_tag}_NULLTEST")
        os.makedirs(nd, exist_ok=True)
        pd.DataFrame({"trial": range(1, len(top_ps)+1), "top_region_p": top_ps}).to_csv(
            os.path.join(nd, "null_pvalues.csv"), index=False)
        _plot_null(nd, top_ps, fpr, ks_p, args.sig_alpha)
        with open(os.path.join(nd, "null_summary.txt"), "w") as fh:
            fh.write(f"NULL TEST ({args.null_trials} random A/B splits of {len(pool)} flows)\n")
            fh.write(f"false-positive rate: {fpr:.4f} (nominal {args.sig_alpha})\n")
            fh.write(f"KS uniformity p-value: {ks_p:.4f} "
                     f"({'PASS uniform' if ks_p>0.05 else 'FAIL not uniform'})\n")
            fh.write(f"interpretation: FPR near {args.sig_alpha} and KS p>0.05 mean the "
                     f"permutation test is well calibrated (does not invent anomalies).\n")
        _log(f"wrote {nd}/null_summary.txt, null_pvalues.csv, null_test.pdf")
        return

    # ---- reduce per-channel REGs and run the analysis ----
    marked = np.array([f["marked"] for f in A], dtype=bool)
    anom_score = np.array([f.get("anom_score", np.nan) for f in A], dtype=float)
    base_out = out_dir or _make_out_dir(args, path, flows, channels)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    ctx = dict(A=A, B=B, movedA=movedA, marked=marked, anom_score=anom_score,
               channels=channels, flows=flows, setA=setA, setB=setB, args=args,
               path=path, rng=rng)

    # one analysis on the chosen representation. For per-channel analysis, run this
    # script once per channel with --reg <channel_name> (same multivariate embed,
    # group attention on all channels, target = that channel).
    _log(f"reg = {_reg_tag(args.reg, channels)}  -> embedding dim {embA.shape[1]}")
    analyze_and_write(embA, embB, base_out, tag=f"reg={_reg_tag(args.reg, channels)}", **ctx)
    return base_out


def _filter_name(args):
    """How A/B were formed, for the summaries: '5 random splits', 'filter method5', 'filter lof'."""
    if getattr(args, "split_type", "filter") == "random":
        return f"{max(2, int(args.n_splits))} random splits"
    return f"filter {args.filter_method}"


def _run_pool_kfold(flows, args, channels, path, ch=None, out_dir=None):
    """--split-type random: no filter. The pool is split into --n-splits random folds; each fold in
    turn is A (target) and the other folds are B (reference), as anomaly_kl_oui.py --split-type random.
    Every flow is in A exactly once, so together the folds score every flow. Each fold is written to
    split<k>/ and the tables are combined at the top of the folder with a 'split' column (region_id
    renumbered to stay unique). Flows are embedded once. Returns the folder, or None if too small."""
    import shutil
    n_splits = max(2, int(args.n_splits))
    if len(flows) < 10 * n_splits:
        print(f"too few flows ({len(flows)}) for {n_splits} splits of >= 10 flows."); return None
    rng = np.random.default_rng(args.seed)
    fold = np.empty(len(flows), dtype=int)
    fold[rng.permutation(len(flows))] = np.arange(len(flows)) % n_splits
    ch = ch or Chronos(device=args.device)
    _log(f"RANDOM split: {n_splits} folds of ~{len(flows) // n_splits:,} flows, no filter; "
         f"embedding {len(flows):,} flows (reg={_reg_tag(args.reg, channels)}) ...")
    emb = ch.embed([f["frame"] for f in flows], channels, args.embed_batch,
                   cap=args.embed_cap, reg_mode=args.reg)
    # every split has A u B = all flows, so the PCA (fitted on A u B) is the same for all of them:
    # project once here and free the raw embeddings (they can be tens of GB with --reg concat)
    _log(f"projecting {emb.shape[0]:,} x {emb.shape[1]:,} embeddings to {args.pca_dim} dims ...")
    emb = project(emb, args.pca_dim)
    base_out = out_dir or _make_out_dir(args, path, flows, channels)
    os.makedirs(base_out, exist_ok=True)
    done, info = [], []
    for k in range(n_splits):
        ia, ib = np.flatnonzero(fold == k), np.flatnonzero(fold != k)
        A = [dict(flows[i], marked=False, anom_score=float("nan"), out_per_ch=[0] * len(channels))
             for i in ia]
        B = [dict(flows[i], marked=False) for i in ib]
        sub = f"split{k + 1}"
        sdir = os.path.join(base_out, sub)
        os.makedirs(sdir, exist_ok=True)
        _log(f"=== split {k + 1}/{n_splits}: A={len(A):,} B={len(B):,} -> {sub}/ ===")
        analyze_and_write(emb[ia], emb[ib], sdir, A=A, B=B, movedA=[],
                          marked=np.zeros(len(A), dtype=bool), anom_score=np.full(len(A), np.nan),
                          channels=channels, flows=flows, setA=A, setB=B, args=args, path=path,
                          rng=np.random.default_rng(args.seed + 1000 + k),
                          tag=f"split {k + 1}/{n_splits}, reg={_reg_tag(args.reg, channels)}")
        n_sig = 0
        fa = os.path.join(sdir, "anomalous_flows.csv")
        if os.path.exists(fa):
            n_sig = len(pd.read_csv(fa, usecols=[0]))
        done.append((sub, sub))
        info.append({"split": sub, "n_A": len(A), "n_B": len(B), "n_flagged": n_sig})
    merge_group_outputs(base_out, done, col="split")
    write_group_config(base_out, done, info, sums=("n_A", "n_regions", "n_significant_regions"),
                       overrides={"n_flows": len(flows), "split_type": "random", "n_splits": n_splits},
                       key="splits")
    with open(os.path.join(base_out, "summary.txt"), "w") as fh:
        fh.write(f"features: {path}\nchannels: {channels}\n")
        fh.write(f"kept flows: {len(flows)}\n")
        fh.write(f"{n_splits} random splits (no filter): each split is A once, the other splits are B; "
                 "details in split<k>/summary.txt\n")
        fh.write("\n".join(f"  {r['split']}: A={r['n_A']:,} B={r['n_B']:,}, {r['n_flagged']:,} flows in "
                           "significant regions" for r in info) + "\n")
    _log(f"{n_splits} splits combined -> {base_out}")
    return base_out


def _reg_tag(reg, channels):
    """Human-readable name of the reg mode for filenames/logs: a channel index ->
    that channel's name; 'target' -> the first channel's name; else the keyword."""
    if isinstance(reg, int):
        return channels[reg] if 0 <= reg < len(channels) else f"ch{reg}"
    if reg == "target":
        return channels[0] if channels else "target"
    return reg                                            # 'mean' / 'concat'


def _make_out_dir(args, path, flows, channels):
    if args.out_dir:
        d = args.out_dir
    else:
        base = os.path.join(args.root, "results", "anomaly_kl")
        fname = os.path.splitext(os.path.basename(path))[0]
        # per-IP (host) feature files are named host_<hash>; carry that into the
        # result dir name so host runs are clearly separated from 5-tuple runs.
        if fname.startswith("host_"):
            tag = "host_" + fname[len("host_"):][:4]
        else:
            tag = fname[:4]
        stem = (f"{tag}_f{len(channels)}"
                f"_b{args.min_bins}_p{args.min_packets}"
                + (f"_split{max(2, int(args.n_splits))}" if getattr(args, "split_type", "filter") == "random"
                   else f"_ref{int(args.ref_frac*100)}_af{int(args.anomaly_frac*100)}_filt-{args.filter_method}")
                + f"_reg-{_reg_tag(args.reg, channels)}_seed{args.seed}"
                + ("_len" if getattr(args, "length_groups", "") else "")
                + ("_no" + "-".join(map(str, args.exclude_ports)) if getattr(args, "exclude_ports", None) else ""))
        os.makedirs(base, exist_ok=True)
        run = 1
        while os.path.exists(os.path.join(base, f"{stem}_run{run}")):
            run += 1
        d = os.path.join(base, f"{stem}_run{run}")
    os.makedirs(d, exist_ok=True)
    _log(f"results -> {d}")
    return d


def analyze_and_write(embA, embB, out_dir, A, B, movedA, marked, anom_score,
                      channels, flows, setA, setB, args, path, rng, tag=""):
    """Project -> KL contributions -> permutation calibration -> regions -> ranking
    -> validation -> write scores/regions/summary + all plots, into out_dir. Used
    once (single reg mode) or once per channel (per-channel mode)."""
    allE = np.vstack([embA, embB])
    P = project(allE, args.pca_dim)
    XA, XB = P[:len(embA)], P[len(embA):]
    _log(f"  [{tag}] projected to {P.shape[1]} dims; computing D_i ...")
    D_raw = kl_contributions(XA, XB, smooth_k=0)
    D = _smooth(D_raw, XA, args.smooth_k) if args.smooth_k > 0 else D_raw   # = kl_contributions(smooth_k)
    dkl = float(D_raw.sum())

    thr, null_region_max = permutation_null(XA, XB, args.perms, args.alpha, rng, smooth_k=args.smooth_k)
    survivors = D > thr
    region = cluster_regions(XA, D, survivors)
    n_regions = len(set(region[region >= 0].tolist()))
    reg_df = rank_regions(region, D, D_raw, dkl, null_region_max, marked=marked, XA=XA)
    n_sig = int((reg_df["p_value"] <= args.sig_alpha).sum()) if len(reg_df) else 0
    sig_ids = set(reg_df.loc[reg_df["p_value"] <= args.sig_alpha, "region_id"].tolist()) \
        if len(reg_df) else set()
    sig_anomaly = np.array([r in sig_ids for r in region], dtype=bool)
    _log(f"  [{tag}] survivors {int(survivors.sum())}/{len(XA)}; regions {n_regions} "
         f"({n_sig} significant); D_KL={dkl:.4g}")

    val = validate(marked, D, sig_anomaly)
    have = ~np.isnan(anom_score)
    if have.sum() >= 5 and np.unique(anom_score[have]).size > 1:
        from scipy.stats import spearmanr
        val["spearman"] = float(spearmanr(anom_score[have], D[have]).correlation)
    else:
        val["spearman"] = float("nan")
    _log(f"  [{tag}] AUROC={val['auroc']:.3f} precision={val['precision']:.3f} "
         f"recall={val['recall']:.3f} spearman={val['spearman']:.3f}")

    pd.DataFrame({
        "cid": [f["cid"] for f in A], "set": "A",
        "marked_anomaly": marked, "D_i": D, "chronos_anom_score": anom_score,
        "survivor": survivors, "region_id": region, "sig_anomaly": sig_anomaly,
        "pc1": XA[:, 0], "pc2": XA[:, 1],                 # 2-D coords for the annotated map
        "n_real": [f["n_real"] for f in A], "n_pkts": [f["n_pkts"] for f in A],
    }).sort_values("D_i", ascending=False).to_csv(os.path.join(out_dir, "scores.csv"), index=False)
    reg_df.to_csv(os.path.join(out_dir, "regions.csv"), index=False)
    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write(f"tag: {tag}\nfeatures: {path}\nchannels: {channels}\n")
        fh.write(f"kept flows: {len(flows)}; split B={len(setB)} A={len(setA)}; "
                 f"anomaly-frac {args.anomaly_frac}; final A={len(A)} (marked {marked.sum()}) B={len(B)}\n")
        fh.write(f"reg={_reg_tag(args.reg, channels)} pca-dim {P.shape[1]} "
                 f"perms {args.perms} alpha {args.alpha} smooth-k {args.smooth_k}\n")
        fh.write(f"survivors {int(survivors.sum())}, regions {n_regions} "
                 f"({n_sig} significant p<={args.sig_alpha}), D_KL={dkl:.6g}\n")
        fh.write(f"VALIDATION AUROC={val['auroc']:.4f} precision={val['precision']:.4f} "
                 f"recall={val['recall']:.4f} spearman={val['spearman']:.4f}\n")
        cols = [c for c in ["rank", "region_id", "size", "score", "share_of_divergence",
                            "p_value", "silhouette", "frac_marked_method5"] if c in reg_df.columns]
        fh.write("\nTOP 15 REGIONS:\n" + reg_df[cols].head(15).to_string(index=False) + "\n")

    _make_plots(out_dir, D, marked, XA, survivors, sig_anomaly, region, sig_ids)
    _plot_excluded(out_dir, movedA, channels, args.holdout, args.band_lo, args.band_hi)
    _plot_clustering(out_dir, XA, D, survivors, region, marked, sig_ids, reg_df,
                     filter_name=("random split, no filter" if getattr(args, "split_type", "filter") == "random"
                                  else {"method5": "Chronos + Method 5", "lof": "LOF"}.get(
                                      args.filter_method, args.filter_method)))
    # anomaly report: regions map, anomalous_flows.csv, one PDF per significant region
    # with ALL its flows, + label-free validation artefacts (see the anomaly report section below)
    write_report(out_dir, A, B, XA, XB, D, region, sig_ids, reg_df,
                 marked, anom_score, channels, args, path)
    _log(f"  [{tag}] wrote outputs to {out_dir}")


def _plot_kl_anomalies(out_dir, A, region, D, reg_df, sig_ids, channels, holdout,
                       per_region=6):
    """Plot the actual time series of the flows KL flags as anomalies, GROUPED BY
    significant region. One page per region: up to `per_region` member flows, each
    with its channels. Flows in the same region should share a pattern (that region
    IS a type of anomaly). A cover line per region gives its stats."""
    if not sig_ids:
        _log("no significant regions -> no KL-anomaly flow plot")
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except Exception:
        return
    C = len(channels)
    # order regions by score (reg_df is already ranked)
    order = [int(r) for r in reg_df["region_id"].tolist() if int(r) in sig_ids] \
        if reg_df is not None and len(reg_df) else sorted(sig_ids)
    pinfo = {int(row.region_id): row for row in reg_df.itertuples()} if reg_df is not None else {}
    path = os.path.join(out_dir, "kl_anomaly_flows.pdf")
    with PdfPages(path) as pdf:
        for r in order:
            members = [i for i in range(len(A)) if region[i] == r]
            if not members:
                continue
            members = sorted(members, key=lambda i: -D[i])[:per_region]   # highest-D first
            rows = len(members); 
            fig, axes = plt.subplots(rows, C, figsize=(4.2 * C, 2.2 * rows),
                                     squeeze=False)
            for ri, mi in enumerate(members):
                fr = A[mi]["frame"]; T = fr.shape[0]; hshow = min(T - holdout, 60)
                for ci, chn in enumerate(channels):
                    ax = axes[ri][ci]
                    ax.plot(range(T), fr[:, ci], color="#1f77b4", lw=0.7)
                    ax.axvline(T - holdout, color="#d62728", ls=":", lw=0.8)   # holdout start
                    if ri == 0:
                        ax.set_title(chn, fontsize=8)
                    if ci == 0:
                        ax.set_ylabel(f"{A[mi]['cid'][:22]}\nD={D[mi]:.2e}", fontsize=6)
                    ax.tick_params(labelsize=5)
            row = pinfo.get(r)
            hdr = (f"REGION {r}  (rank {int(row.rank)}, n={int(row.size)}, "
                   f"share={row.share_of_divergence:.1%}, p={row.p_value:.3f}, "
                   f"Method5-overlap={getattr(row,'frac_marked_method5',float('nan')):.0%})"
                   if row is not None else f"REGION {r}")
            fig.suptitle(hdr + f"   -- showing {len(members)} highest-D members "
                         f"(red line = holdout start)", fontsize=10)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    _log(f"wrote {path} ({len(order)} significant regions)")


def _plot_clustering(out_dir, XA, D, survivors, region, marked, sig_ids=None, reg_df=None,
                     filter_name="Chronos + Method 5"):
    """Two side-by-side 2-D views of A in embedding space:
      LEFT  = anomalies found by the KL method (survivors, coloured by region)
      RIGHT = anomalies found by Chronos + Method 5 (the interval-marked flows)
    So you can eyeball how the two detectors agree in the same space."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    # a 2-D layout: PCA is already applied; use first 2 dims (or t-SNE if wanted)
    xy = XA[:, :2]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.6))

    # LEFT: KL method -- highlight the SIGNIFICANT regions (p<=sig_alpha) in
    # distinct colours; non-significant survivors are muted grey, background
    # light grey. These significant regions are the method's real anomalies.
    xy = XA[:, :2]
    sig = set(sig_ids) if sig_ids else set()
    # p-value lookup for the legend
    pmap = {}
    if reg_df is not None and len(reg_df):
        pmap = dict(zip(reg_df["region_id"], reg_df["p_value"]))
    ax[0].scatter(xy[~survivors, 0], xy[~survivors, 1], s=6, c="#eeeeee",
                  label="not anomalous", zorder=1)
    nonsig = survivors & ~np.isin(region, list(sig)) if sig else survivors
    if nonsig.any():
        ax[0].scatter(xy[nonsig, 0], xy[nonsig, 1], s=10, c="#bbbbbb",
                      edgecolors="none", alpha=0.6, zorder=2,
                      label=f"survivors, non-significant (n={int(nonsig.sum())})")
    # significant regions, sorted by size, distinct colours
    sig_sorted = sorted(sig, key=lambda r: -(int((region == r).sum())))
    cmap = plt.get_cmap("tab10")
    for gi, r in enumerate(sig_sorted):
        m = region == r
        pv = pmap.get(r, float("nan"))
        ax[0].scatter(xy[m, 0], xy[m, 1], s=42, c=[cmap(gi % 10)],
                      edgecolors="k", linewidths=0.5, zorder=5,
                      label=f"region {r}  (n={int(m.sum())}, p={pv:.3f})")
    ax[0].set_title(f"KL method: {len(sig)} SIGNIFICANT region(s) "
                    f"(p<=sig_alpha) of {len(set(region[region>=0]))} total")
    ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2")
    ax[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.005, 1.0),
                 framealpha=0.9, borderaxespad=0.)

    # RIGHT: Chronos + Method 5 -- marked flows in red
    ax[1].scatter(xy[~marked, 0], xy[~marked, 1], s=8, c="#e2e2e2",
                  label="normal", zorder=1)
    ax[1].scatter(xy[marked, 0], xy[marked, 1], s=16, c="#d62728",
                  edgecolors="none", alpha=0.55, zorder=3,
                  label=f"{filter_name} anomaly (n={int(marked.sum())})")
    ax[1].set_title(f"{filter_name}: {int(marked.sum())} anomalies")
    ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2")
    ax[1].legend(fontsize=8, loc="upper left")

    fig.suptitle("A in Chronos-2 REG embedding space (PCA 2-D)  --  "
                 f"left: KL significant regions   right: {filter_name} labels", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(out_dir, "clustering.png")
    fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
    _log(f"wrote {out}")


def _plot_excluded(out_dir, movedA, channels, holdout, q_lo, q_hi, max_pages=60):
    """One page per excluded (anomalous) flow: for each channel, history +
    forecast band + actual, with the channels that broke the band flagged red."""
    if not movedA:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except Exception:
        return
    C = len(channels)
    ncols = min(C, 3); nrows = int(np.ceil(C / ncols))
    path = os.path.join(out_dir, "excluded_flows.pdf")
    with PdfPages(path) as pdf:
        for f in movedA[:max_pages]:
            fr = f["frame"]; T = fr.shape[0]
            if T <= holdout:                              # too short to show a holdout (e.g. LOF)
                continue
            hshow = min(T - holdout, 40)
            lo, med, hi = f.get("band", (None, None, None))
            fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 2.6 * nrows))
            axes = np.atleast_1d(axes).flatten()
            for ci, chn in enumerate(channels):
                ax = axes[ci]
                h0 = max(0, T - holdout - hshow)              # clamp: flow may be short
                hx = np.arange(h0, T - holdout)
                fx = np.arange(T - holdout, T)
                ax.plot(hx, fr[h0:T - holdout, ci], color="#444", lw=0.7)
                if lo is not None:
                    ax.plot(fx, med[:, ci], color="blue", lw=0.9)
                    ax.fill_between(fx, lo[:, ci], hi[:, ci], color="blue", alpha=0.15)
                ax.plot(fx, fr[T - holdout:, ci], color="green", lw=0.9, ls="--")
                broke = f.get("out_per_ch", [0] * C)[ci]
                col = "#d62728" if broke else "#2ca02c"
                ax.set_title(f"{chn}  ({broke} bins out)", fontsize=8, color=col)
                ax.tick_params(labelsize=6)
            for j in range(C, len(axes)):
                axes[j].axis("off")
            fig.suptitle(f"EXCLUDED {f['cid']}   span={f.get('span','?')}  "
                         f"pkts={int(f.get('n_pkts',0))}   "
                         f"[grey=history blue=forecast+band green=actual; red title = broke band]",
                         fontsize=9)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    _log(f"wrote {path} ({min(len(movedA), max_pages)} excluded flows)")


def _hist_bins(x, n):
    """n bins, or 1 when the values are (almost) all equal (numpy cannot split a tiny range)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return 1
    try:
        np.histogram_bin_edges(x, n)
        return n
    except ValueError:
        return 1


def _make_plots(out_dir, D, marked, XA, survivors, sig_anomaly=None, region=None, sig_ids=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except Exception:
        return
    with PdfPages(os.path.join(out_dir, "validation.pdf")) as pdf:
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))

        # (1) D_i distribution: Method-5-marked vs rest (visualises AUROC)
        if marked.any() and (~marked).any():
            ax[0].hist(D[~marked], bins=_hist_bins(D[~marked], 50), alpha=0.6, label="rest", color="#888",
                       density=True)
            ax[0].hist(D[marked], bins=_hist_bins(D[marked], 50), alpha=0.7, label="Method-5 anomaly",
                       color="#d62728", density=True)
            ax[0].set_title("D_i: Method-5-marked vs rest (density)")
            ax[0].legend(); ax[0].set_xlabel("D_i")

        # (2) ROC curve of D_i for Method-5 labels -> the AUROC value made visual
        if marked.any() and (~marked).any():
            from sklearn.metrics import roc_curve, roc_auc_score
            fpr, tpr, _ = roc_curve(marked.astype(int), D)
            auc = roc_auc_score(marked.astype(int), D)
            ax[1].plot(fpr, tpr, color="#1f77b4", lw=1.6, label=f"AUROC = {auc:.3f}")
            ax[1].plot([0, 1], [0, 1], color="#bbb", ls="--", lw=1, label="chance")
            ax[1].set_xlabel("false-positive rate"); ax[1].set_ylabel("true-positive rate")
            ax[1].set_title("ROC: D_i as detector of Method-5 anomalies")
            ax[1].legend(loc="lower right")
        else:
            ax[1].axis("off")

        # (3) D_i in SIGNIFICANT regions vs everything else -- shows the significant
        # regions really are the high-D_i tail (why they survive the test).
        if sig_anomaly is not None and sig_anomaly.any():
            ax[2].hist(D[~sig_anomaly], bins=_hist_bins(D[~sig_anomaly], 50), alpha=0.55, label="not in a sig. region",
                       color="#888", density=True)
            ax[2].hist(D[sig_anomaly], bins=_hist_bins(D[sig_anomaly], 30), alpha=0.8,
                       label=f"in a significant region (n={int(sig_anomaly.sum())})",
                       color="#2ca02c", density=True)
            ax[2].set_title("D_i: significant regions vs rest")
            ax[2].legend(); ax[2].set_xlabel("D_i")
        else:
            ax[2].text(0.5, 0.5, "no significant regions", ha="center", va="center",
                       transform=ax[2].transAxes); ax[2].axis("off")

        fig.suptitle("Validation of the KL method", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.95]); pdf.savefig(fig); plt.close(fig)


# ==================================================================================================
# ANOMALY REPORT (formerly anomaly_report.py) -- called at the end of every run.
# anomaly_report.py  (src/methods/)  -- called at the end of every anomaly_kl.py run.
#
# Turns the significant regions of a run into reviewable artefacts. Everything is
# written into the run directory:
#
#   regions_map.png          (1) embedding map: significant regions coloured and labelled
#                                (rank, service, size); right panel = anomalous flows
#                                coloured by temporal pattern
#   anomalous_flows.csv      (2) one row per flow in a SIGNIFICANT region: region, conn id,
#                                protocol, endpoints, service, timing, temporal pattern,
#                                per-channel stats, D_i, typicality, nearest normal flow ...
#   regions/region_XX_R<id>.pdf (3) one PDF per significant region with ALL its flows:
#                                p1 overview (summary, time-strip, overlay), p2 contrast vs
#                                reference + nearest normal flows, p3.. every member flow
#   region_summary.csv       per significant region: service/protocol mix, endpoints,
#                                temporal-pattern mix, synchrony, contrast highlights
#   region_contrast.csv      per region x feature: region vs reference (Cohen's d, KS)
#   nearest_reference.csv    for each region, the k closest NORMAL (reference) flows
#   review_sample.csv / review_key.csv / review_sample.pdf
#                            blinded sample (flagged + random normal flows, shuffled) for
#                            manual labelling -> precision estimate without labels
#   embeddings_proj.npz      projected embeddings + D_i + regions (re-analysis w/o re-embed)
#   run_config.json          every argument + counts (reproducibility)
#   README_outputs.txt       description of all files / columns
#
# Endpoint convention: a connection id is "ip:port<->ip:port" (canonical order). The
# DESTINATION is taken as the endpoint with the LOWER port (the service side); the
# other endpoint is the source. Per-IP (host) runs have no ports -> endpoints empty.
# ==================================================================================================
SERVICES = {20: "FTP-data", 21: "FTP", 22: "SSH", 23: "Telnet", 25: "SMTP", 53: "DNS",
            67: "DHCP", 68: "DHCP", 80: "HTTP", 110: "POP3", 123: "NTP", 137: "NetBIOS",
            138: "NetBIOS", 139: "NetBIOS", 143: "IMAP", 161: "SNMP", 443: "HTTPS/QUIC",
            445: "SMB", 465: "SMTPS", 514: "Syslog", 587: "SMTP", 853: "DNS-over-TLS",
            993: "IMAPS", 995: "POP3S", 1194: "OpenVPN", 1900: "SSDP", 3053: "svc:3053",
            3389: "RDP", 5222: "XMPP", 5223: "XMPP-TLS", 5228: "GCM/FCM", 5353: "mDNS",
            5355: "LLMNR", 6881: "BitTorrent", 7000: "cast", 8009: "cast", 8080: "HTTP-alt",
            8443: "HTTPS-alt", 51820: "WireGuard",
            # IoT-typical
            1883: "MQTT", 8883: "MQTT-TLS", 5683: "CoAP", 5684: "CoAP-DTLS", 554: "RTSP",
            8554: "RTSP-alt", 3478: "STUN/TURN", 5349: "STUN/TURN-TLS", 19302: "STUN(Google)",
            49152: "UPnP", 6667: "IRC", 1080: "SOCKS", 9100: "printer", 631: "IPP"}


def _rlog(msg):
    print(f"[report] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# per-flow descriptors                                                         #
# --------------------------------------------------------------------------- #
def service_name(port):
    if port is None:
        return "host"
    if port in SERVICES:
        return SERVICES[port]
    return f"port:{port}" if port < 1024 else f"hi:{port}"


def endpoints(cid):
    """-> (src_ip, src_port, dst_ip, dst_port). For a 5-tuple id the log gives no
    source/destination labels, so the SERVICE side is inferred: if exactly one port is a
    known service port (SERVICES), that side is the destination even when it is the
    larger port (e.g. DHCP 68->67); otherwise fall back to the lower port."""
    cid = str(cid)
    if "<->" not in cid:
        return cid, None, "", None                          # host-mode id = IP
    eps = []
    for p in cid.split("<->"):
        p = p.rsplit("/", 1)[0]
        ip, _, port = p.rpartition(":")
        try:
            eps.append((ip, int(port)))
        except ValueError:
            eps.append((p, None))
    (a_ip, a_p), (b_ip, b_p) = eps[0], eps[1]
    if a_p is None or b_p is None:
        return a_ip, a_p, b_ip, b_p
    a_known, b_known = a_p in SERVICES, b_p in SERVICES
    if a_known and not b_known:
        return b_ip, b_p, a_ip, a_p                          # a is the service -> dst
    if b_known and not a_known:
        return a_ip, a_p, b_ip, b_p                          # b is the service -> dst
    # both or neither known: lower port is the service side
    if a_p < b_p:
        return b_ip, b_p, a_ip, a_p
    return a_ip, a_p, b_ip, b_p


def _router_from_cid(cid):
    """Router prefix from ids written by new_data_feature_extractor.py (<router12>_<uid>_<ms>)."""
    m = re.match(r"^([0-9a-fA-F]{12})_\d+_\d+$", str(cid))
    return m.group(1) if m else ""


def flow_endpoints(f):
    """Endpoints of a flow: parsed from the id when it is "ip:port<->ip:port", else from
    the metadata columns of the features file (router logs: device + dst_port)."""
    cid = str(f["cid"])
    if "<->" in cid:
        return endpoints(cid)
    m = f.get("meta") or {}
    src = m.get("src_ip") or m.get("device") or m.get("oui") or cid
    sp = m.get("src_port")
    sp = int(sp) if sp is not None and sp == sp and int(sp) >= 0 else None
    dp = m.get("dst_port")
    dp = int(dp) if dp is not None and dp == dp and int(dp) > 0 else None
    return str(src), sp, str(m.get("dst_ip") or ""), dp


def temporal_profile(frame, t0, step, pc_idx):
    """Describe WHEN a flow is active. Activity = any channel non-zero in the bin
    (padding bins are all-zero). Returns a dict incl. a coarse pattern label."""
    act = np.abs(frame).sum(axis=1) > 0
    pc = frame[:, pc_idx]
    T = len(act)
    n_act = int(act.sum())
    idx = np.flatnonzero(act)
    # bursts = runs of consecutive active bins
    if n_act:
        breaks = np.flatnonzero(np.diff(idx) > 1)
        starts = np.r_[idx[0], idx[breaks + 1]]
        ends = np.r_[idx[breaks], idx[-1]]
    else:
        starts = ends = np.array([], dtype=int)
    lens = ends - starts + 1
    gaps = starts[1:] - ends[:-1] - 1 if len(starts) > 1 else np.array([])
    period_bins, strength = np.nan, np.nan
    x = act.astype(float) - act.mean()
    if T >= 8 and x.std() > 0:
        n = int(2 ** math.ceil(math.log2(2 * T)))
        f = np.fft.rfft(x, n)
        acf = np.fft.irfft(f * np.conj(f), n)[:T]
        acf = acf / acf[0]
        lo, hi = 2, max(3, T // 2)
        if hi > lo:
            lag = int(np.argmax(acf[lo:hi])) + lo
            period_bins, strength = float(lag), float(acf[lag])
    starts_iv = np.diff(starts) if len(starts) > 2 else np.array([])
    gap_cv = float(np.std(gaps) / np.mean(gaps)) if len(gaps) >= 2 and np.mean(gaps) > 0 else np.nan
    step_min = step.total_seconds() / 60.0
    frac = n_act / T if T else 0.0
    if frac >= 0.8:
        label = "continuous"
    elif len(starts) == 1:
        label = "single-burst"
    elif (strength == strength and strength >= 0.5 and len(starts) >= 3):
        label = f"periodic (~{period_bins * step_min:.0f} min)"
    elif len(starts_iv) >= 3 and np.std(starts_iv) / max(np.mean(starts_iv), 1e-9) < 0.25:
        label = f"periodic (~{np.median(starts_iv) * step_min:.0f} min)"
    elif frac < 0.3:
        label = "sporadic"
    else:
        label = "intermittent"
    peak = int(np.argmax(pc)) if T else 0
    hours = [(t0 + i * step).hour for i in idx] if n_act else []
    return {
        "start_time": t0, "end_time": t0 + (T - 1) * step,
        "duration_h": (T - 1) * step_min / 60.0, "span_bins": T, "active_bins": n_act,
        "active_frac": frac, "n_bursts": int(len(starts)),
        "max_burst_bins": int(lens.max()) if len(lens) else 0,
        "median_gap_bins": float(np.median(gaps)) if len(gaps) else np.nan,
        "gap_cv": gap_cv,
        "period_min": period_bins * step_min if period_bins == period_bins else np.nan,
        "period_strength": strength,
        "peak_time": t0 + peak * step, "peak_packets": float(pc[peak]) if T else 0.0,
        "dominant_hour": Counter(hours).most_common(1)[0][0] if hours else -1,
        "temporal_pattern": label,
        "_active_idx": idx,
    }


def channel_stats(frame, channels):
    act = np.abs(frame).sum(axis=1) > 0
    out = {}
    for c, ch in enumerate(channels):
        col = frame[:, c]
        out[f"{ch}_mean_active"] = float(col[act].mean()) if act.any() else 0.0
        out[f"{ch}_max"] = float(col.max()) if len(col) else 0.0
    return out


def _concentration(counter):
    tot = sum(counter.values())
    if tot <= 0 or len(counter) <= 1:
        return 1.0
    H = -sum((c / tot) * math.log(c / tot) for c in counter.values() if c > 0)
    return float(1.0 - H / math.log(len(counter)))


def _frac(s):
    """Fraction of 1s in a 0/1 metadata column; NaN when the column is absent/empty."""
    v = pd.to_numeric(pd.Series(s), errors="coerce")
    return float(v.mean()) if v.notna().any() else np.nan


def _mix(values, k=None):
    """All values (or the top k) sorted by frequency: "a: 12 (60%); b: 8 (40%)"."""
    c = Counter(v for v in values if v is not None and str(v) != "" and str(v) != "nan")
    tot = sum(c.values()) or 1
    return "; ".join(f"{v}: {n} ({100 * n / tot:.0f}%)" for v, n in c.most_common(k))


def _short(mix, k=5):
    """First k entries of a _mix string + '(+N more)' -- for the PDF header only."""
    parts = [p for p in str(mix).split("; ") if p]
    return "; ".join(parts[:k]) + (f"  (+{len(parts) - k} more, see region_composition.csv)"
                                    if len(parts) > k else "")


# --------------------------------------------------------------------------- #
# main entry                                                                   #
# --------------------------------------------------------------------------- #
def write_report(out_dir, A, B, XA, XB, D, region, sig_ids, reg_df, marked, anom_score,
                 channels, args, path):
    step = pd.Timedelta(pd.tseries.frequencies.to_offset(args.bin))
    pc_idx = channels.index("packet_count") if "packet_count" in channels else 0
    sig_ids = set(int(r) for r in sig_ids)
    _write_config(out_dir, args, path, channels, A, B, region, sig_ids)
    if not getattr(args, "no_save_embeddings", False):
        np.savez_compressed(os.path.join(out_dir, "embeddings_proj.npz"),
                            XA=XA.astype(np.float32), XB=XB.astype(np.float32),
                            cidA=np.array([f["cid"] for f in A]),
                            cidB=np.array([f["cid"] for f in B]),
                            D=D.astype(np.float32), region=region.astype(np.int32))
    _sigalpha_sweep(out_dir, XA, region, reg_df, channels, args)
    if not sig_ids:
        _rlog("no significant regions -> only config/embeddings/sweep written")
        _write_readme(out_dir, channels)
        return

    rank_of = {int(r): int(k) for r, k in zip(reg_df["region_id"], reg_df["rank"])}
    info = reg_df.set_index("region_id")
    order = sorted(sig_ids, key=lambda r: rank_of.get(r, 10 ** 6))
    members = {r: np.flatnonzero(region == r) for r in order}

    # per-point silhouette over clustered survivors (if affordable)
    psil = np.full(len(XA), np.nan)
    clustered = np.flatnonzero(region >= 0)
    if 3 <= len(clustered) <= 20000 and len(set(region[clustered])) >= 2:
        from sklearn.metrics import silhouette_samples
        psil[clustered] = silhouette_samples(XA[clustered], region[clustered])

    from sklearn.neighbors import NearestNeighbors
    nnB = NearestNeighbors(n_neighbors=1).fit(XB)

    # ---------- (2) anomalous_flows.csv ----------
    rows, prof_cache = [], {}
    for r in order:
        idx = members[r]
        cen = XA[idx].mean(0)
        cd = np.linalg.norm(XA[idx] - cen, axis=1)
        med = float(np.median(cd)) or 1.0
        dists, nbr = nnB.kneighbors(XA[idx])
        d_rank = (-D[idx]).argsort().argsort() + 1
        for j, i in enumerate(idx):
            f = A[i]
            prof = temporal_profile(f["frame"], f["t0"], step, pc_idx)
            prof_cache[i] = prof
            s_ip, s_p, d_ip, d_p = flow_endpoints(f)
            m = f.get("meta") or {}
            row = {
                "region_rank": rank_of.get(r), "region_id": r,
                "region_p_value": float(info.loc[r, "p_value"]),
                "region_share_of_divergence": float(info.loc[r, "share_of_divergence"]),
                "conn_id": f["cid"], "protocol": f.get("proto", ""),
                "router": m.get("router") or _router_from_cid(f["cid"]), "device": m.get("device", ""),
                "oui": m.get("oui", ""), "is_iot": m.get("is_iot", ""),
                "conn_direction": m.get("conn_direction", ""), "has_ech": m.get("has_ech", ""),
                "src_ip": s_ip, "src_port": s_p, "dst_ip": d_ip, "dst_port": d_p,
                "service": service_name(d_p),
                "n_packets": f["n_pkts"],
            }
            row.update({k: v for k, v in prof.items() if not k.startswith("_")})
            row.update(channel_stats(f["frame"], channels))
            row.update({
                "D_i": float(D[i]), "D_rank_in_region": int(d_rank[j]),
                "typicality": float(cd[j] / med),             # ~1 typical, >>1 region outlier
                "point_silhouette": float(psil[i]),
                "filter_marked": bool(marked[i]),
                "filter_score": float(anom_score[i]) if anom_score[i] == anom_score[i] else np.nan,
                "nearest_normal_cid": B[int(nbr[j, 0])]["cid"],
                "nearest_normal_dist": float(dists[j, 0]),
            })
            rows.append(row)
    flows_df = pd.DataFrame(rows).sort_values(["region_rank", "D_i"], ascending=[True, False])
    svc_by_region = flows_df.groupby("region_id")["service"].agg(lambda s: Counter(s).most_common(1)[0][0])
    flows_df.insert(4, "region_service", flows_df["region_id"].map(svc_by_region))
    flows_df.to_csv(os.path.join(out_dir, "anomalous_flows.csv"), index=False)
    _rlog(f"anomalous_flows.csv: {len(flows_df)} flows in {len(order)} significant regions")

    # ---------- contrast vs reference, nearest references ----------
    rng = np.random.default_rng(getattr(args, "seed", 0))
    bsel = rng.choice(len(B), min(len(B), 20000), replace=False)
    ref_feats = pd.DataFrame([_feature_vec(B[k], channels, step, pc_idx) for k in bsel])
    contrast_rows, near_rows, summary_rows = [], [], []
    nnBk = NearestNeighbors(n_neighbors=min(10, len(XB))).fit(XB)
    for r in order:
        idx = members[r]
        reg_feats = pd.DataFrame([_feature_vec(A[i], channels, step, pc_idx, prof_cache.get(i))
                                  for i in idx])
        contrast_rows += _contrast(r, reg_feats, ref_feats)
        dist, nb = nnBk.kneighbors(XA[idx].mean(0, keepdims=True))
        for k, (dd, bi) in enumerate(zip(dist[0], nb[0])):
            pb = temporal_profile(B[bi]["frame"], B[bi]["t0"], step, pc_idx)
            near_rows.append({"region_id": r, "region_rank": rank_of.get(r), "k": k + 1,
                              "_b_index": int(bi),
                              "ref_conn_id": B[bi]["cid"], "dist_to_region_centroid": float(dd),
                              "ref_temporal_pattern": pb["temporal_pattern"],
                              "ref_n_packets": B[bi]["n_pkts"]})
        summary_rows.append(_region_summary(r, rank_of, info, flows_df, A, idx, prof_cache, step,
                                            contrast_rows))
    contrast_df = pd.DataFrame(contrast_rows)
    contrast_df.to_csv(os.path.join(out_dir, "region_contrast.csv"), index=False)
    pd.DataFrame(near_rows).drop(columns=["_b_index"]).to_csv(
        os.path.join(out_dir, "nearest_reference.csv"), index=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(out_dir, "region_summary.csv"), index=False)
    summary_df = _add_verdict_and_global(summary_df, flows_df, A, step, pc_idx)
    summary_df.to_csv(os.path.join(out_dir, "region_summary.csv"), index=False)
    _write_composition(out_dir, flows_df, rank_of)
    _write_profiles_txt(out_dir, summary_df)
    _plot_region_heatmap(out_dir, summary_df)
    _plot_Di_by_service(out_dir, D, region, order, flows_df, rank_of)
    _plot_region_similarity(out_dir, flows_df, order, rank_of)
    _rlog("region_summary.csv, region_contrast.csv, nearest_reference.csv written")

    # ---------- (1) region map ----------
    _plot_region_map(out_dir, XA, region, order, rank_of, svc_by_region, flows_df, A)

    # ---------- (3) one PDF per significant region with ALL its flows ----------
    if not getattr(args, "no_region_pdfs", False):
        rdir = os.path.join(out_dir, "regions")
        os.makedirs(rdir, exist_ok=True)
        cap = int(getattr(args, "max_flows_per_region", 0) or 0)
        for r in order:
            _region_pdf(rdir, r, rank_of, A, B, members[r], D, prof_cache, channels, step,
                        pc_idx, summary_df, contrast_df, near_rows, cap)
        _rlog(f"wrote {len(order)} region PDFs to {rdir}")

    # ---------- blinded review sample ----------
    _review_sample(out_dir, A, flows_df, region, sig_ids, channels, step, pc_idx,
                   int(getattr(args, "review_n", 30)), rng)
    if not getattr(args, "no_case_files", False):
        try:
            import case_files
            case_files.write_case_files(out_dir, A, B, flows_df, summary_df, contrast_df, near_rows,
                                        order, rank_of, channels, step, pc_idx, args, path)
        except Exception as e:
            _rlog(f"case files skipped: {type(e).__name__}: {e}")
    _write_readme(out_dir, channels)


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _feature_vec(f, channels, step, pc_idx, prof=None):
    prof = prof or temporal_profile(f["frame"], f["t0"], step, pc_idx)
    v = channel_stats(f["frame"], channels)
    v.update({"active_frac": prof["active_frac"], "span_bins": prof["span_bins"],
              "n_bursts": prof["n_bursts"], "log_n_packets": math.log1p(f["n_pkts"])})
    return v


def _contrast(r, reg, ref):
    from scipy.stats import ks_2samp
    out = []
    for col in reg.columns:
        a, b = reg[col].to_numpy(float), ref[col].to_numpy(float)
        sp = math.sqrt((np.var(a) + np.var(b)) / 2) or 1e-12
        try:
            ks = ks_2samp(a, b)
            kst, ksp = float(ks.statistic), float(ks.pvalue)
        except Exception:
            kst, ksp = np.nan, np.nan
        out.append({"region_id": r, "feature": col,
                    "region_median": float(np.median(a)), "reference_median": float(np.median(b)),
                    "cohens_d": float((a.mean() - b.mean()) / sp),
                    "ks_stat": kst, "ks_p": ksp})
    return out


def _write_composition(out_dir, flows_df, rank_of):
    """region_composition.csv: EVERY value of each descriptor in each significant region,
    one row per (region, field, value) with the number and share of the region's flows."""
    f = flows_df.copy()
    f["destination"] = [f"{a}:{b}" if a else f"{p}/{b}" for a, b, p in
                        zip(f["dst_ip"], f["dst_port"], f["protocol"])]
    fields = ["service", "protocol", "destination", "src_ip", "router", "oui", "conn_direction",
              "is_iot", "has_ech", "temporal_pattern"]
    rows = []
    for rid, g in f.groupby("region_id"):
        n = len(g)
        for fld in fields:
            if fld not in g.columns:
                continue
            vc = g[fld].astype(str).replace({"": None, "nan": None, "None": None}).dropna().value_counts()
            for val, cnt in vc.items():
                rows.append({"region_rank": rank_of.get(rid), "region_id": rid,
                             "field": "source" if fld == "src_ip" else fld, "value": val,
                             "n_flows": int(cnt), "pct_of_region": round(100.0 * cnt / n, 1)})
    pd.DataFrame(rows).sort_values(["region_rank", "field", "n_flows"], ascending=[True, True, False]) \
        .to_csv(os.path.join(out_dir, "region_composition.csv"), index=False)



def _verdict(port_c, ip_c, thr=0.6):
    """Same rule as analyze_regions.py: a region is coherent when most of its flows share
    a service port or a source/destination."""
    if port_c == port_c and port_c >= thr:
        return "COHERENT (dominant service)"
    if ip_c == ip_c and ip_c >= thr:
        return "COHERENT (dominant source/destination)"
    return "mixed / possibly noise"


def _add_verdict_and_global(summary_df, flows_df, A, step, pc_idx):
    """Verdict + how each region compares with ALL flows of A (packets, duration)."""
    s = summary_df.copy()
    g_pk = float(np.median([f["n_pkts"] for f in A]))
    g_span = float(np.median([len(f["frame"]) for f in A]))
    spans = flows_df.groupby("region_id")["span_bins"].median()
    s["verdict"] = [_verdict(a, b) for a, b in zip(s["port_concentration"], s["ip_concentration"])]
    s["global_median_n_packets"] = g_pk
    s["packets_vs_global"] = s["median_n_packets"] / (g_pk or 1)
    s["median_span_bins"] = s["region_id"].map(spans)
    s["global_median_span_bins"] = g_span
    s["span_vs_global"] = s["median_span_bins"] / (g_span or 1)
    return s


def _write_profiles_txt(out_dir, s):
    """Human-readable profile of every significant region with ALL values (no top-N)."""
    def g(row, k, fmt="{}"):
        v = row.get(k, "")
        return fmt.format(v) if v == v and v != "" else "-"
    lines = [f"PROFILES OF THE {len(s)} SIGNIFICANT REGIONS (all values, sorted by frequency)",
             "verdict: COHERENT = >=60% concentration on one service or one source/destination", ""]
    for _, row in s.sort_values("region_rank").iterrows():
        lines += [
            "=" * 90,
            f"REGION #{int(row.region_rank)} (id {int(row.region_id)})   flows={int(row.n_flows)}   "
            f"p={row.p_value:.3f}   share of divergence={row.share_of_divergence:.1%}   "
            f"silhouette={g(row, 'silhouette', '{:.2f}')}",
            f"  verdict: {row.verdict}   (port concentration {g(row, 'port_concentration', '{:.2f}')}, "
            f"ip concentration {g(row, 'ip_concentration', '{:.2f}')})",
            f"  vs all flows: packets {row.median_n_packets:.0f} vs {row.global_median_n_packets:.0f} "
            f"(x{row.packets_vs_global:.1f}),  span {row.median_span_bins:.0f} vs "
            f"{row.global_median_span_bins:.0f} bins (x{row.span_vs_global:.1f})",
            f"  seen {row.first_seen} -> {row.last_seen};  filter-marked {row.frac_filter_marked:.0%}"
            + (f";  IoT {row.frac_iot:.0%};  ECH {row.frac_ech:.0%}" if row.get("frac_iot") == row.get("frac_iot") else ""),
            f"  synchrony {g(row, 'sync_jaccard', '{:.2f}')};  peak co-activity "
            f"{g(row, 'peak_coactivity_frac', '{:.0%}')} at {g(row, 'peak_coactivity_time')}",
            f"  most different from reference: {g(row, 'most_different_features')}",
            f"  services:      {g(row, 'service_mix')}",
            f"  protocols:     {g(row, 'protocol_mix')}",
            f"  destinations:  {g(row, 'top_destinations')}",
            f"  sources:       {g(row, 'top_sources')}",
        ]
        for k, lab in (("top_routers", "routers"), ("oui_mix", "OUI"), ("direction_mix", "direction")):
            if str(row.get(k, "")) not in ("", "nan"):
                lines.append(f"  {lab + ':':14s} {row[k]}")
        lines.append(f"  temporal:      {g(row, 'temporal_pattern_mix')}")
        lines.append("")
    with open(os.path.join(out_dir, "region_profiles.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _plot_region_heatmap(out_dir, s):
    """Region x property heatmap: colour = value normalised per column, number = raw value."""
    cols = [c for c in ["n_flows", "share_of_divergence", "p_value", "silhouette",
                        "port_concentration", "ip_concentration", "sync_jaccard",
                        "packets_vs_global", "span_vs_global", "frac_filter_marked",
                        "frac_iot", "frac_ech"] if c in s.columns and s[c].notna().any()]
    if not cols or len(s) == 0:
        return
    plt = _mpl()
    M = s.sort_values("region_rank")
    data = M[cols].to_numpy(dtype=float)
    lo, hi = np.nanmin(data, 0), np.nanmax(data, 0)
    dn = (data - lo) / np.where(hi > lo, hi - lo, 1.0)
    fig, ax = plt.subplots(figsize=(1.15 * len(cols) + 3.5, 0.42 * len(M) + 2))
    im = ax.imshow(np.nan_to_num(dn, nan=0.0), aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=40, ha="right", fontsize=8)
    svc = M["service_mix"].astype(str).str.split(";").str[0].str.replace(
        r"(:\s+\d+)?\s*\(\d+%\)\s*$", "", regex=True).str.strip()
    ax.set_yticks(range(len(M)))
    ax.set_yticklabels([f"#{int(a)} R{int(b)} {c}" for a, b, c in zip(M.region_rank, M.region_id, svc)],
                       fontsize=8)
    for i in range(len(M)):
        for j in range(len(cols)):
            v = data[i, j]
            if v == v:
                ax.text(j, i, f"{v:.2g}", ha="center", va="center", fontsize=6.5,
                        color="white" if dn[i, j] < 0.6 else "black")
    ax.set_title("significant regions x properties (colour = per-column normalised, text = value)")
    fig.colorbar(im, ax=ax, fraction=0.025, label="relative (per column)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "region_heatmap.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_Di_by_service(out_dir, D, region, order, flows_df, rank_of):
    """D_i of the flows of each significant region, grouped by the region's dominant
    service, against all other flows of A."""
    plt = _mpl()
    svc_of = flows_df.groupby("region_id")["service"].agg(lambda x: Counter(x).most_common(1)[0][0])
    fig, ax = plt.subplots(figsize=(11, 5))
    rest = ~np.isin(region, order)
    ax.hist(D[rest], bins=_hist_bins(D[rest], 60), color="#cccccc", alpha=0.7, density=True, label=f"other flows (n={int(rest.sum())})")
    groups = {}
    for r in order:
        groups.setdefault(svc_of.get(r, "?"), []).extend(D[region == r].tolist())
    cmap = plt.get_cmap("tab10")
    for gi, (svc, vals) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))):
        ax.hist(vals, bins=_hist_bins(vals, 30), color=cmap(gi % 10), alpha=0.6, density=True, label=f"{svc} (n={len(vals)})")
    ax.set_xlabel("D_i (local KL contribution)"); ax.set_ylabel("density")
    ax.set_title("D_i by dominant service of the significant region (right = more specific to the target set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "Di_by_service.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_region_similarity(out_dir, flows_df, order, rank_of):
    """Jaccard overlap of the endpoint sets (sources + destinations) between significant
    regions. High overlap = probably the same behaviour split into several regions."""
    if len(order) < 2:
        return
    plt = _mpl()
    f = flows_df.copy()
    f["dest"] = [f"{a}:{b}" if a else f"{p}/{b}" for a, b, p in zip(f["dst_ip"], f["dst_port"], f["protocol"])]
    sets = {r: set(f.loc[f.region_id == r, "src_ip"].astype(str)) | set(f.loc[f.region_id == r, "dest"])
            for r in order}
    n = len(order)
    J = np.array([[len(sets[a] & sets[b]) / max(len(sets[a] | sets[b]), 1) for b in order] for a in order])
    svc = f.groupby("region_id")["service"].agg(lambda x: Counter(x).most_common(1)[0][0])
    labs = [f"#{rank_of.get(r)} R{r} {svc.get(r, '')}" for r in order]
    fig, ax = plt.subplots(figsize=(0.55 * n + 4, 0.5 * n + 3))
    im = ax.imshow(J, cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(labs, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(labs, fontsize=7)
    for i in range(n):
        for j in range(n):
            if i != j and J[i, j] >= 0.05:
                ax.text(j, i, f"{J[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if J[i, j] < 0.6 else "black")
    ax.set_title("overlap of endpoints between regions (Jaccard)\nhigh = same sources/destinations, "
                 "likely one behaviour split in several regions")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "region_similarity.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)

def _region_summary(r, rank_of, info, flows_df, A, idx, prof_cache, step, contrast_rows):
    sub = flows_df[flows_df.region_id == r]
    ports = Counter(p for p in sub["dst_port"] if p == p and p is not None)
    ips = Counter(list(sub["src_ip"]) + [x for x in sub["dst_ip"] if x])
    sync, peak_frac, peak_time = _synchrony([A[i] for i in idx],
                                            [prof_cache[i]["_active_idx"] for i in idx], step)
    con = [c for c in contrast_rows if c["region_id"] == r]
    top = sorted(con, key=lambda c: -abs(c["cohens_d"]))[:3]
    return {
        "region_rank": rank_of.get(r), "region_id": r, "n_flows": len(idx),
        "p_value": float(info.loc[r, "p_value"]),
        "share_of_divergence": float(info.loc[r, "share_of_divergence"]),
        "silhouette": float(info.loc[r, "silhouette"]) if "silhouette" in info.columns else np.nan,
        "service_mix": _mix(sub["service"]), "protocol_mix": _mix(sub["protocol"]),
        "top_destinations": _mix([f"{a}:{b}" if a else f"{p}/{b}" for a, b, p in
                                  zip(sub["dst_ip"], sub["dst_port"], sub["protocol"])]),
        "top_routers": _mix(sub["router"]) if (sub["router"] != "").any() else "",
        "top_sources": _mix(sub["src_ip"]),
        "port_concentration": _concentration(ports) if ports else np.nan,
        "ip_concentration": _concentration(ips),
        "temporal_pattern_mix": _mix(sub["temporal_pattern"]),
        "sync_jaccard": sync,
        "peak_coactivity_frac": peak_frac, "peak_coactivity_time": peak_time,
        "first_seen": sub["start_time"].min(), "last_seen": sub["end_time"].max(),
        "median_n_packets": float(sub["n_packets"].median()),
        "frac_filter_marked": float(sub["filter_marked"].mean()),
        "oui_mix": _mix(sub["oui"]) if (sub["oui"].astype(str) != "").any() else "",
        "frac_iot": _frac(sub["is_iot"]), "frac_ech": _frac(sub["has_ech"]),
        "direction_mix": _mix(sub["conn_direction"]) if (sub["conn_direction"].astype(str) != "").any() else "",
        "most_different_features": "; ".join(f"{c['feature']} (d={c['cohens_d']:+.2f})" for c in top),
    }


def _synchrony(flows, active_idx, step, max_pairs_members=150):
    """Do the region's flows act at the SAME absolute moments? sync_jaccard = mean
    pairwise Jaccard of absolute active-bin sets; peak_coactivity = largest fraction of
    members active in one bin (and when)."""
    if not flows:
        return np.nan, np.nan, None
    g0 = min(f["t0"] for f in flows)
    sets = []
    for f, ai in zip(flows, active_idx):
        k0 = int(round((f["t0"] - g0) / step))
        sets.append(set((ai + k0).tolist()))
    cnt = Counter(b for s in sets for b in s)
    if cnt:
        b, c = cnt.most_common(1)[0]
        peak_frac, peak_time = c / len(sets), g0 + b * step
    else:
        peak_frac, peak_time = np.nan, None
    sel = sets if len(sets) <= max_pairs_members else \
        [sets[i] for i in np.random.default_rng(0).choice(len(sets), max_pairs_members, replace=False)]
    js = []
    for i in range(len(sel)):
        for j in range(i + 1, len(sel)):
            u = len(sel[i] | sel[j])
            if u:
                js.append(len(sel[i] & sel[j]) / u)
    return (float(np.mean(js)) if js else np.nan), peak_frac, peak_time


def _reg_label(args, channels):
    reg = getattr(args, "reg", "target")
    if isinstance(reg, int):
        return channels[reg] if 0 <= reg < len(channels) else f"ch{reg}"
    return channels[0] if reg == "target" and channels else str(reg)


def _sigalpha_sweep(out_dir, XA, region, reg_df, channels, args):
    """sig-alpha sweep for THIS run's representation (e.g. --reg concat): one panel per
    threshold, significant regions coloured. sig-alpha only selects which of the run's
    regions count as significant, so nothing is recomputed. A region keeps the same
    colour in every panel (colour = its rank), so you can follow it across thresholds."""
    raw = getattr(args, "sweep_sig_alphas", "0.01,0.025,0.05,0.1,0.15,0.2")
    alphas = sorted(float(x) for x in (raw if isinstance(raw, (list, tuple))
                                       else str(raw).replace(" ", "").split(",")) if x != "")
    if not alphas:
        return
    plt = _mpl()
    xy = XA[:, :2]
    label = _reg_label(args, channels)
    has = len(reg_df) > 0
    colour = {}
    if has:
        cmap = plt.get_cmap("tab20")
        for k, rid in enumerate(reg_df.sort_values("rank")["region_id"]):
            colour[int(rid)] = cmap(k % 20)
    fig, axes = plt.subplots(1, len(alphas), figsize=(3.4 * len(alphas), 3.6), squeeze=False)
    rows = []
    for j, sa in enumerate(alphas):
        ax = axes[0][j]
        ids = sorted(int(x) for x in reg_df.loc[reg_df["p_value"] <= sa, "region_id"]) if has else []
        in_sig = np.isin(region, ids) if ids else np.zeros(len(region), bool)
        ax.scatter(xy[~in_sig, 0], xy[~in_sig, 1], s=3, c="#e6e6e6", zorder=1, rasterized=True)
        for rid in ids:
            m = region == rid
            ax.scatter(xy[m, 0], xy[m, 1], s=9, color=colour.get(rid, "k"), zorder=3)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"sig-alpha = {sa}\n{len(ids)} reg / {int(in_sig.sum())} flows", fontsize=9)
        rows.append({"sig_alpha": sa, "n_significant_regions": len(ids),
                     "n_anomalous_flows": int(in_sig.sum())})
    perms = getattr(args, "perms", 20)
    fig.suptitle(f"sig-alpha sweep -- reg = {label}   (with {perms} permutations the smallest "
                 f"attainable p is {1 / (perms + 1):.3f})", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(os.path.join(out_dir, "sweep_sigalpha.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "sweep_sigalpha_counts.csv"), index=False)
    _rlog(f"sweep_sigalpha.png: " + ", ".join(f"{r['sig_alpha']}->{r['n_significant_regions']}" for r in rows))


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _plot_region_map(out_dir, XA, region, order, rank_of, svc_by_region, flows_df, A):
    plt = _mpl()
    xy = XA[:, :2]
    fig, ax = plt.subplots(1, 2, figsize=(17, 7.2))
    insig = ~np.isin(region, order)
    for a in ax:
        a.scatter(xy[insig, 0], xy[insig, 1], s=3, c="#e4e4e4", zorder=1, rasterized=True)
        a.set_xlabel("PC1"); a.set_ylabel("PC2")
    cmap = plt.get_cmap("tab20")
    for gi, r in enumerate(order):
        m = region == r
        ax[0].scatter(xy[m, 0], xy[m, 1], s=14, color=cmap(gi % 20), zorder=3,
                      label=f"#{rank_of.get(r)} R{r} {svc_by_region.get(r, '?')} (n={int(m.sum())})")
        cx, cy = np.median(xy[m, 0]), np.median(xy[m, 1])
        ax[0].annotate(f"#{rank_of.get(r)} {svc_by_region.get(r, '')}", (cx, cy), fontsize=7,
                       weight="bold", ha="center",
                       bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8), zorder=4)
    ax[0].set_title(f"{len(order)} significant regions (label = rank, service)")
    ax[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0), framealpha=0.9)
    pats = flows_df["temporal_pattern"].str.replace(r" \(.*\)", "", regex=True)
    cid_to_i = {f["cid"]: i for i, f in enumerate(A)}
    pal = plt.get_cmap("Set1")
    for gi, p in enumerate(sorted(pats.unique())):
        ii = [cid_to_i[c] for c in flows_df.loc[pats == p, "conn_id"]]
        ax[1].scatter(xy[ii, 0], xy[ii, 1], s=14, color=pal(gi % 9), label=f"{p} (n={len(ii)})", zorder=3)
    ax[1].set_title("anomalous flows by temporal pattern")
    ax[1].legend(fontsize=8)
    fig.suptitle("Significant regions in the Chronos-2 REG embedding (PCA 2-D)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "regions_map.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def _time_strip(flows, step, pc_idx, max_cols=4000):
    g0 = min(f["t0"] for f in flows)
    g1 = max(f["t0"] + (len(f["frame"]) - 1) * step for f in flows)
    nb = int(round((g1 - g0) / step)) + 1
    pool = max(1, int(math.ceil(nb / max_cols)))
    M = np.zeros((len(flows), nb // pool + 1), dtype=np.float32)
    for i, f in enumerate(flows):
        k0 = int(round((f["t0"] - g0) / step))
        cols = (k0 + np.arange(len(f["frame"]))) // pool
        np.maximum.at(M[i], cols, np.log1p(f["frame"][:, pc_idx]))
    return M, g0, g1


def _region_pdf(rdir, r, rank_of, A, B, idx, D, prof_cache, channels, step, pc_idx,
                summary_df, contrast_df, near_rows, cap):
    plt = _mpl()
    import matplotlib.dates as mdates
    from matplotlib.backends.backend_pdf import PdfPages
    rank = rank_of.get(r)
    idx = idx[np.argsort([A[i]["t0"] for i in idx])]              # chronological
    flows = [A[i] for i in idx]
    srow = summary_df[summary_df.region_id == r].iloc[0]
    path = os.path.join(rdir, f"region_{rank:02d}_R{r}.pdf")
    with PdfPages(path) as pdf:
        # ---- page 1: overview ----
        fig = plt.figure(figsize=(16, 11))
        gs = fig.add_gridspec(3, 1, height_ratios=[0.5, 1.7, 1.2])
        ax0 = fig.add_subplot(gs[0]); ax0.axis("off")
        lines = [f"REGION #{rank} (id {r})   flows={int(srow.n_flows)}   p={srow.p_value:.3f}   "
                 f"share of divergence={srow.share_of_divergence:.1%}   silhouette={srow.silhouette:.2f}",
                 f"verdict: {srow.verdict}   packets x{srow.packets_vs_global:.1f} and duration "
                 f"x{srow.span_vs_global:.1f} vs all flows",
                 f"service: {_short(srow.service_mix)}     protocol: {_short(srow.protocol_mix)}",
                 f"destinations: {_short(srow.top_destinations)}",
                 f"sources: {_short(srow.top_sources)}",
                 f"temporal patterns: {_short(srow.temporal_pattern_mix)}",
                 f"synchrony (mean Jaccard of active bins) = {srow.sync_jaccard:.2f};  "
                 f"peak co-activity {srow.peak_coactivity_frac:.0%} of flows at {srow.peak_coactivity_time}",
                 f"seen {srow.first_seen} -> {srow.last_seen};  filter-marked {srow.frac_filter_marked:.0%}"
                 + (f";  IoT {srow.frac_iot:.0%};  ECH {srow.frac_ech:.0%}" if srow.frac_iot == srow.frac_iot else "")
                 + (f";  OUI: {_short(srow.oui_mix, 3)}" if srow.oui_mix else ""),
                 f"most different from reference: {srow.most_different_features}"]
        ax0.text(0.0, 1.0, "\n".join(lines), va="top", family="monospace", fontsize=9)
        M, g0, g1 = _time_strip(flows, step, pc_idx)
        ax1 = fig.add_subplot(gs[1])
        ax1.imshow(M, aspect="auto", cmap="magma", interpolation="nearest",
                   extent=[mdates.date2num(g0), mdates.date2num(g1), len(flows), 0])
        ax1.xaxis_date(); ax1.set_ylabel("flow (by start time)")
        ax1.set_title("time-strip: every flow of the region on the ABSOLUTE time axis "
                      "(colour = log(1+packets)); vertical stripes = synchronised activity")
        ax2 = fig.add_subplot(gs[2])
        for f in flows:
            t = [f["t0"] + k * step for k in range(len(f["frame"]))]
            ax2.plot(t, f["frame"][:, pc_idx], lw=0.5, alpha=0.35, color="#1f77b4")
        ax2.set_ylabel(channels[pc_idx]); ax2.set_title("overlay of all flows (absolute time)")
        fig.autofmt_xdate(); fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        # ---- page 2: contrast vs reference + nearest normal flows ----
        fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
        con = contrast_df[contrast_df.region_id == r].sort_values("cohens_d")
        ax[0].barh(con["feature"], con["cohens_d"],
                   color=["#d62728" if v > 0 else "#1f77b4" for v in con["cohens_d"]])
        ax[0].axvline(0, color="k", lw=0.8)
        ax[0].set_title("region vs reference: Cohen's d per feature\n(|d|>0.8 large difference)")
        ax[0].tick_params(axis="y", labelsize=7)
        for f in flows:
            v = f["frame"][:, pc_idx]
            ax[1].plot(np.arange(len(v)), v, lw=0.6, alpha=0.25, color="#d62728")
        for nr in [n for n in near_rows if n["region_id"] == r]:
            v = B[nr["_b_index"]]["frame"][:, pc_idx]
            ax[1].plot(np.arange(len(v)), v, lw=1.0, alpha=0.8, color="#2ca02c")
        ax[1].set_xlabel("bins since flow start"); ax[1].set_ylabel(channels[pc_idx])
        ax[1].set_title("red = region flows, green = 10 nearest NORMAL (reference) flows")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # ---- pages 3..: every member flow (8 per page, all channels) ----
        sel = idx if not cap else idx[np.argsort(-D[idx])][:cap]
        sel = sel[np.argsort([A[i]["t0"] for i in sel])]
        per = 8
        for s in range(0, len(sel), per):
            chunk = sel[s:s + per]
            fig, axes = plt.subplots(len(chunk), len(channels),
                                     figsize=(3.4 * len(channels), 1.6 * len(chunk) + 0.8),
                                     squeeze=False)
            for ri, i in enumerate(chunk):
                f = A[i]; pr = prof_cache[i]
                t = [f["t0"] + k * step for k in range(len(f["frame"]))]
                for c, ch in enumerate(channels):
                    a = axes[ri][c]
                    a.plot(t, f["frame"][:, c], lw=0.7, color="#1f77b4")
                    a.tick_params(labelsize=5)
                    loc = mdates.AutoDateLocator(minticks=2, maxticks=3)
                    a.xaxis.set_major_locator(loc)
                    a.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
                    a.xaxis.get_offset_text().set_fontsize(5)
                    if ri == 0:
                        a.set_title(ch, fontsize=8)
                axes[ri][0].set_ylabel(f"{f['cid'][:34]}\nD={D[i]:.1e}  {pr['temporal_pattern']}",
                                       fontsize=5.5)
            fig.suptitle(f"REGION #{rank} (id {r}) -- flows {s + 1}-{s + len(chunk)} of {len(sel)}"
                         + (f" (top {cap} by D_i)" if cap and len(idx) > cap else ""), fontsize=10)
            fig.tight_layout(rect=[0, 0, 1, 0.97]); pdf.savefig(fig); plt.close(fig)


def _review_sample(out_dir, A, flows_df, region, sig_ids, channels, step, pc_idx, n, rng):
    """Blinded set for manual labelling: n flagged flows (spread over regions) + n
    random non-flagged flows, shuffled. review_key.csv holds the answers -- keep it
    away from the reviewer. Precision estimate = fraction of flagged ones the reviewer
    calls anomalous; the normal half measures the reviewer's own base rate."""
    if n <= 0 or len(flows_df) == 0:
        return
    per_region = max(1, n // max(1, flows_df.region_id.nunique()))
    flagged = pd.concat([g.sample(min(len(g), per_region), random_state=0)
                         for _, g in flows_df.groupby("region_id")]).head(n)
    cid_to_i = {f["cid"]: i for i, f in enumerate(A)}
    normal_pool = np.flatnonzero(~np.isin(region, list(sig_ids)))
    norm = rng.choice(normal_pool, min(n, len(normal_pool)), replace=False)
    items = [(cid_to_i[c], "flagged", int(rid)) for c, rid in zip(flagged.conn_id, flagged.region_id)]
    items += [(int(i), "normal", -1) for i in norm]
    perm = rng.permutation(len(items))
    rows, key = [], []
    for b, k in enumerate(perm, 1):
        i, lab, rid = items[k]
        f = A[i]
        s_ip, s_p, d_ip, d_p = flow_endpoints(f)
        T = len(f["frame"])
        rows.append({"blind_id": b, "conn_id": f["cid"], "protocol": f.get("proto", ""),
                     "src_ip": s_ip, "src_port": s_p, "dst_ip": d_ip, "dst_port": d_p,
                     "start_time": f["t0"], "end_time": f["t0"] + (T - 1) * step,
                     "n_packets": f["n_pkts"],
                     "verdict (normal | unusual-benign | suspicious | cannot-tell)": "",
                     "reason": "", "missing_information": ""})
        key.append({"blind_id": b, "truth": lab, "region_id": rid})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "review_sample.csv"), index=False)
    pd.DataFrame(key).to_csv(os.path.join(out_dir, "review_key.csv"), index=False)
    plt = _mpl()
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(os.path.join(out_dir, "review_sample.pdf")) as pdf:
        for s in range(0, len(rows), 8):
            chunk = rows[s:s + 8]
            fig, axes = plt.subplots(len(chunk), 1, figsize=(12, 1.5 * len(chunk) + 0.6), squeeze=False)
            for ri, row in enumerate(chunk):
                f = A[cid_to_i[row["conn_id"]]]
                axes[ri][0].plot(f["frame"][:, pc_idx], lw=0.7)
                axes[ri][0].set_ylabel(f"#{row['blind_id']}", fontsize=8)
                axes[ri][0].tick_params(labelsize=6)
            fig.suptitle("blinded review sample (packet count per bin; labels in review_key.csv)",
                         fontsize=9)
            fig.tight_layout(rect=[0, 0, 1, 0.96]); pdf.savefig(fig); plt.close(fig)
    _rlog(f"review_sample.csv/.pdf: {len(rows)} blinded flows (key in review_key.csv)")


def _write_config(out_dir, args, path, channels, A, B, region, sig_ids):
    cfg = {k: (v if isinstance(v, (int, float, str, bool, type(None), list)) else str(v))
           for k, v in vars(args).items()}
    cfg.update({"features_file": str(path), "channels": channels, "n_A": len(A), "n_B": len(B),
                "n_regions": int(len(set(region[region >= 0].tolist()))),
                "n_significant_regions": len(sig_ids)})
    with open(os.path.join(out_dir, "run_config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2, default=str)


def _write_readme(out_dir, channels):
    txt = f"""OUTPUTS OF THIS RUN
regions_map.png        embedding map; left = significant regions (label #rank), right = anomalous
                       flows coloured by temporal pattern
clustering.png         KL significant regions (left) vs filter-marked flows (right)
sweep_sigalpha.png     this run's regions at each threshold of --sig-alphas (one panel per
                       threshold; a region keeps its colour); counts in sweep_sigalpha_counts.csv
anomalous_flows.csv    one row per flow in a significant region (p <= sig-alpha):
  region_rank/region_id/region_p_value/region_share_of_divergence/region_service
  conn_id, protocol    unit id ("ip:port<->ip:port"; host runs: the IP; router logs:
                       "router|device|proto/port") and L4 protocol
  router, device       router folder and device (MAC as logged) -- router-log data only
  oui, is_iot          device vendor prefix (first 3 MAC bytes) and IoT flag (new router logs)
  conn_direction       local / out / in (new router logs)
  has_ech              1 if the connection had a client hello with a mitm_force SNI (ECH)
  src_ip/src_port, dst_ip/dst_port   dst = endpoint with the LOWER port (service side);
                       router logs: src = device, dst_port from the log, no IPs
  service              name of the destination port (HTTPS/QUIC, DNS, ...; hi:<port> if unknown)
  start_time/end_time/duration_h/span_bins/active_bins/active_frac    timing of the flow
  temporal_pattern     continuous | single-burst | periodic (~N min) | sporadic | intermittent
  n_bursts/max_burst_bins/median_gap_bins/gap_cv   burst structure (gap_cv ~0 = regular)
  period_min/period_strength   dominant period of activity (autocorrelation peak, 0..1)
  peak_time/peak_packets/dominant_hour
  <channel>_mean_active/<channel>_max   for channels {channels}
  D_i/D_rank_in_region  local KL contribution (higher = more specific to the target set)
  typicality           distance to region centre / region median (>>1 = atypical member)
  point_silhouette     how well the flow belongs to its region (-1..1)
  filter_marked/filter_score   flagged by the independent filter (method5/lof) used for B
  nearest_normal_cid/nearest_normal_dist   closest REFERENCE flow in the embedding
region_summary.csv     per region: verdict, packets_vs_global, span_vs_global,
                       service/protocol/endpoint mix, temporal-pattern mix,
                       oui_mix, frac_iot, frac_ech, direction_mix (new router logs),
                       sync_jaccard (0..1, flows active at the same moments), peak co-activity,
                       port/ip concentration, the 3 features most different from reference
region_composition.csv EVERY service / protocol / destination / source / router / OUI / direction /
                       IoT / ECH / temporal-pattern value per region, with n_flows and pct_of_region
region_profiles.txt    readable profile of every significant region with ALL values, a verdict
                       (COHERENT = >=60% on one service or one source/destination, else "mixed /
                       possibly noise") and packets/duration compared with all flows of A
region_heatmap.png     significant regions x properties (colour per column, value in the cell)
Di_by_service.png      D_i of each region's flows by dominant service, vs all other flows
region_similarity.png  endpoint overlap (Jaccard) between regions: high = one behaviour split
                       into several regions
region_contrast.csv    per region x feature: medians, Cohen's d, KS statistic/p vs reference
nearest_reference.csv  10 closest NORMAL flows to each region centre (side-by-side review)
regions/region_XX_R<id>.pdf   p1 overview + time-strip + overlay, p2 contrast + nearest normal,
                       p3.. ALL member flows (8 per page, every channel, absolute time)
cases/case_XX_R<id>.pdf  dossier per significant region for a networking specialist: case sheet
                       (identity, scale, why flagged in network terms, service guide, missing data),
                       device history over the whole period, peer comparison, raw packet excerpt
                       (with --raw-logs-dir); excerpts also in cases/case_packets.csv
case_review_form.csv   one row per case: verdict (normal | unusual-benign | suspicious |
                       cannot-tell), reason, missing information, reviewer, date
review_sample.csv/.pdf blinded flagged+normal flows for manual labelling (same four verdicts; do
                       this BEFORE reading the case files, which are not blind); answers in
review_key.csv         (do not show the key to the reviewer)
embeddings_proj.npz    XA/XB projected embeddings, cids, D_i, region labels
run_config.json        all arguments and counts
"""
    with open(os.path.join(out_dir, "README_outputs.txt"), "w") as fh:
        fh.write(txt)


if __name__ == "__main__":
    main()
