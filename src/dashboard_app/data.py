"""Reading results and data files (cached): CSVs, run configs, the per-flow signal parquets."""
import glob
import json
import os

import numpy as np
import pandas as pd
import streamlit as st

from .settings import DEF_FLOW_PARQUET, FLOW_PARQUET_BY_BIN, PROJECT_ROOT


def map_unique(series, fn):
    """series.map(fn) evaluated once per DISTINCT value (OUIs repeat a lot: 100k rows, a few hundred OUIs)."""
    u = pd.unique(series)
    return series.map(dict(zip(u, (fn(x) for x in u))))


def as_bool(v):
    """'True' / '1' / '1.0' -> True (flag columns read from CSV)."""
    return str(v).strip().lower() in ("true", "1", "1.0")


def resolve_parquet(data_dir, preferred_path, patterns=None):
    """The data parquet a page uses, chosen automatically (no sidebar widget, no paths shown): the
    run's own file if it exists, else the first file in the data folder matching `patterns`."""
    if preferred_path and os.path.exists(preferred_path):
        return preferred_path
    for pat in (patterns or ["*.parquet"]):
        hits = sorted(glob.glob(os.path.join(data_dir, pat)))
        if hits:
            return hits[0]
    return preferred_path


def flag_mask(sc):
    """A boolean 'flagged as anomaly' mask, whatever the method's column is."""
    for col in ("anomaly", "survivor", "sig_anomaly"):
        if col in sc.columns:
            s = sc[col]
            if s.dtype == object:
                return s.map(as_bool).astype(bool)
            return s.astype(bool)
    return pd.Series(False, index=sc.index)


def fast_read_csv(path, **kw):
    """pandas.read_csv with the multi-threaded pyarrow parser (several× faster on big results files);
    falls back to the default parser if pyarrow can't handle the file."""
    try:
        return pd.read_csv(path, engine="pyarrow", **kw)
    except Exception:
        return pd.read_csv(path, **kw)


@st.cache_resource(show_spinner=False)
def read_csv_cached(path):
    # shared read-only frame (cache_data would deserialize a fresh copy on every rerun)
    return fast_read_csv(path) if os.path.exists(path) else pd.DataFrame()


@st.cache_data(show_spinner=False)
def read_config(run_folder):
    f = os.path.join(run_folder, "run_config.json")
    try:
        return json.load(open(f)) if os.path.exists(f) else {}
    except Exception:
        return {}


def config_channels(cfg, default=("packet_count",)):
    ch = cfg.get("channels")
    if isinstance(ch, list):
        return [str(c) for c in ch]
    if isinstance(ch, str) and ch:
        return [c.strip() for c in ch.split(",") if c.strip()]
    return list(default)


def resolve_flow_parquet(cfg):
    """The correct per-flow signal parquet for this run: the exact file it embedded if run_config
    recorded it, else the aggregated file whose BIN matches (results depend on the data's bin)."""
    feat = cfg.get("features_file") or cfg.get("csv") or ""
    if feat:
        return feat if os.path.isabs(feat) else os.path.join(PROJECT_ROOT, feat.lstrip("./"))
    name = FLOW_PARQUET_BY_BIN.get(str(cfg.get("bin", "")).lower().strip())
    return os.path.join(PROJECT_ROOT, "data", "parquet", name) if name else DEF_FLOW_PARQUET


# ----------------------------------------------------------------------------
# The per-flow signal parquets (new_data_aggregated_*.parquet)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def flow_meta_map(path):
    """conn_id -> protocol/src_port/dst_port/oui (one row per conn_id). Reads only those columns, so it is
    cheap even on the big flow parquet; used to annotate flows and the forecast series (device maker)."""
    want = ["conn_id", "protocol", "src_port", "dst_port", "oui"]
    try:
        import pyarrow.parquet as pq
        cols = [c for c in want if c in set(pq.ParquetFile(path).schema.names)]
    except Exception:
        return pd.DataFrame()
    if "conn_id" not in cols:
        return pd.DataFrame()
    d = pd.read_parquet(path, columns=cols)
    return d.drop_duplicates("conn_id").astype({"conn_id": str}).set_index("conn_id")


@st.cache_resource(show_spinner=False)
def load_flow_parquet(path):
    # cache_resource = ONE shared object: st.cache_data would hand back a deserialized COPY of the whole
    # (~300 MB) table on every call, i.e. on every rerun. Treat the result as read-only.
    # read ONLY the columns the flow plots use (drops bytes/router/oui/is_iot/conn_direction/has_ech):
    # less I/O + RAM, no change to anything shown. Falls back to all columns if the schema can't be read.
    want = ["conn_id", "datetime", "packet_count", "fwd_packet_count", "bwd_packet_count",
            "fwd_mean_packet_size", "bwd_mean_packet_size", "fwd_mean_iat", "bwd_mean_iat",
            "fwd_std_packet_size", "bwd_std_packet_size", "fwd_max_iat", "bwd_max_iat",
            "protocol", "src_port", "dst_port"]
    try:
        import pyarrow.parquet as pq
        have = set(pq.ParquetFile(path).schema.names)
        cols = [c for c in want if c in have]
    except Exception:
        cols = None
    df = pd.read_parquet(path, columns=cols) if cols else pd.read_parquet(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    pkt = "packet_count"
    if pkt in df.columns:
        df["total_packet_count"] = df[pkt]
    if all(c in df.columns for c in ["fwd_mean_packet_size", "fwd_packet_count", "bwd_mean_packet_size", "bwd_packet_count"]):
        df["total_mean_packet_size"] = np.where(
            df[pkt] > 0, (df["fwd_mean_packet_size"].fillna(0) * df["fwd_packet_count"].fillna(0) +
                          df["bwd_mean_packet_size"].fillna(0) * df["bwd_packet_count"].fillna(0)) / df[pkt], 0)
    if all(c in df.columns for c in ["fwd_mean_iat", "bwd_mean_iat"]):
        df["total_mean_iat"] = df[["fwd_mean_iat", "bwd_mean_iat"]].mean(axis=1, skipna=True).fillna(0)
    # downcast floats to shrink RAM + speed ops (displayed values unchanged). conn_id is left as-is
    # (object) because it is used in groupby/merge and category dtype changes that behavior.
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    # sorted by flow, so each flow is one contiguous block of rows (see flow_row_index)
    df["conn_id"] = df["conn_id"].astype(str)
    return df.sort_values(["conn_id", "datetime"], kind="stable").reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def flow_row_index(path):
    """conn_id -> (first_row, end_row) in load_flow_parquet(path): a flow is a slice, not a 10M-row scan."""
    ids = load_flow_parquet(path)["conn_id"].to_numpy()
    if not len(ids):
        return {}
    cut = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    starts, ends = np.r_[0, cut], np.r_[cut, len(ids)]
    return dict(zip(ids[starts].tolist(), zip(starts.tolist(), ends.tolist())))


@st.cache_data(show_spinner=False)
def get_flow_frames(parquet_path, cids, channels, bin_freq="1min"):
    """Cached: build per-flow frames for the given conn_ids. Keyed on path + cids + channels + bin
    (all cheap to hash), so it is NOT recomputed on every rerun the way passing the 295 MB DataFrame
    would force. This was the main reason the flow pages reloaded slowly."""
    df, idx = load_flow_parquet(parquet_path), flow_row_index(parquet_path)
    return _flow_frames(df, idx, list(cids), list(channels), bin_freq)


def _flow_frames(df, idx, cids, channels, bin_freq):
    flows = {}
    for cid in dict.fromkeys(str(c) for c in cids):
        if cid not in idx:
            continue
        a, b = idx[cid]
        gg = df.iloc[a:b]          # already sorted by datetime within the flow
        gg = gg.drop_duplicates("datetime", keep="first").set_index("datetime")
        # time step taken from the DATA (smallest gap between rows), not from a config value that may
        # not match the file: a wrong grid would drop real points or insert fake zeros
        dif = np.diff(gg.index.values).astype("timedelta64[s]").astype(np.int64)
        dif = dif[dif > 0]
        step = pd.Timedelta(seconds=int(dif.min())) if dif.size else pd.Timedelta(bin_freq)
        full = pd.date_range(gg.index.min(), gg.index.max(), freq=step)
        for ch in channels:
            if ch == "mean_iat" and ch not in gg.columns and "total_mean_iat" in gg.columns:
                gg["mean_iat"] = gg["total_mean_iat"]
            if ch == "mean_packet_size" and ch not in gg.columns and "total_mean_packet_size" in gg.columns:
                gg["mean_packet_size"] = gg["total_mean_packet_size"]
        cols = {ch: (pd.to_numeric(gg[ch], errors="coerce") if ch in gg.columns else pd.Series(0.0, index=gg.index))
                for ch in channels}
        frame = pd.DataFrame(cols).reindex(full).fillna(0.0)
        flows[str(cid)] = {"cid": str(cid), "frame": frame[channels].to_numpy(dtype=np.float32), "index": full,
                           "protocol": gg["protocol"].iloc[0] if "protocol" in gg.columns else "N/A",
                           "src_port": gg["src_port"].iloc[0] if "src_port" in gg.columns else "N/A",
                           "dst_port": gg["dst_port"].iloc[0] if "dst_port" in gg.columns else "N/A"}
    return flows


# ----------------------------------------------------------------------------
# KL per device maker (OUI) runs
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def split_load_scores(run_folder):
    """Original anomaly_kl split layout: concat every split*/scores_all.csv with a 'split' column."""
    dfs = []
    for sf in sorted(glob.glob(os.path.join(run_folder, "split*"))):
        f = os.path.join(sf, "scores_all.csv")
        if os.path.exists(f):
            d = fast_read_csv(f)
            d["split"] = os.path.basename(sf)
            dfs.append(d)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
