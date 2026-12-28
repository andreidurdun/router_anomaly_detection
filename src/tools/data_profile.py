#!/usr/bin/env python3
"""
data_profile.py  (src/tools/)  -- profile the project's data files: what is in them, how much,
how good, how it is spread over routers, device makers (OUI), protocols, ports and time.

Reads every data file STREAMING (pyarrow batches), never whole: memory stays at a few GB even
for the 7-8 GB flow parquets (the biggest single item is the per-flow table of ONE router).
Writes a folder with PNG plots, CSV tables and one self-contained HTML report (report.html; the
images sit next to it in png/, so copy the whole folder).

What it profiles (each part is skipped if its file is missing, or with --skip):
  flows5   new_data_aggregated_5min.parquet   rows, column quality (missing / zero / negative),
  flows60  new_data_aggregated_60s.parquet    the feature channels' distributions and correlation,
                                              time coverage and collection gaps per router,
                                              flows per router and OUI, flow durations and the
                                              length groups (30 / 120 / 480 / 1440 min), protocol
                                              and port mix (443 share), per-OUI comparisons, and the
                                              same counts without the HTTP / QUIC flows (--web-ports)
  series   oui_series.parquet                 series per OUI / direction, length, active share
  windows  oui_windows.parquet                windows per OUI, active bins per window (empty ones)
  packets  the packet store (one folder per router): packets / connections per router, log
                                              files over time and the gaps between them, packet
                                              sizes and inter-packet gaps (from a sample of routers),
                                              store consistency (state.json vs parquet rows)
Orphan packets and bad lines are not kept in the data; they are read from a pipeline log if one
is given with --pipeline-log (e.g. journalctl -u anomaly-pipeline > pipeline.log).

Times are UTC. "Flow" = one connection (conn_id). Flow duration = span in bins x bin size, the
same definition anomaly_kl.py uses for --min-bins and --length-groups.

USAGE
  cd /mnt/anomaly_detection
  python src/tools/data_profile.py                                   # all parts -> results/profile/<date>/
  python src/tools/data_profile.py --skip flows60,packets            # leave parts out
  python src/tools/data_profile.py --max-rows 20000000               # quick look: first 20 M rows of each flow file
  python src/tools/data_profile.py --pipeline-log pipeline.log       # + orphan packets / bad lines
  python src/tools/data_profile.py --web-ports 80,443,8080           # ports treated as HTTP / QUIC
  python src/tools/data_profile.py --data-dir DIR --packets-dir DIR --out DIR

Read-only on the data: writes only into --out.
"""
import argparse
import glob
import html
import json
import os
import re
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import matplotlib.dates as mdates                                   # noqa: E402
from matplotlib.colors import LogNorm                               # noqa: E402

ROOT = os.environ.get("ANOMALY_ROOT", "/mnt/anomaly_detection")
EDGES_MIN = [30, 120, 480, 1440]                                    # anomaly_kl --length-groups
LG_LABELS = ["< 30 min", "30 min - 2 h", "2 - 8 h", "8 - 24 h", ">= 24 h"]
# finer duration intervals for the "flows per duration interval" table (minutes; last one open-ended)
FINE_EDGES_MIN = [2, 5, 10, 15, 30, 60, 120, 240, 480, 720, 1440, 2880, 10080]
NUM_CHANNELS = ["packet_count", "fwd_packet_count", "bwd_packet_count", "fwd_bytes", "bwd_bytes",
                "fwd_mean_packet_size", "bwd_mean_packet_size", "fwd_mean_iat", "bwd_mean_iat",
                "fwd_std_packet_size", "bwd_std_packet_size", "fwd_max_iat", "bwd_max_iat"]
KL_CHANNELS = ["packet_count", "fwd_mean_iat", "bwd_mean_iat", "fwd_mean_packet_size", "bwd_mean_packet_size"]
META_COLS = ["conn_id", "datetime", "router", "oui", "is_iot", "protocol", "src_port", "dst_port",
             "conn_direction", "has_ech"]

# log-spaced histogram for positive values: 20 bins per decade from 1e-6 to 1e13
LOG_LO, LOG_PER_DEC, LOG_DECS = -6, 20, 19
LOG_NB = LOG_PER_DEC * LOG_DECS
LOG_EDGES = 10.0 ** (LOG_LO + np.arange(LOG_NB + 1) / LOG_PER_DEC)

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
TEXT2 = "#666666"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# --------------------------------------------------------------------------- #
# Small helpers                                                                #
# --------------------------------------------------------------------------- #
def log_bins(v):
    """Bin index of positive values in LOG_EDGES (clipped to the range)."""
    i = np.floor((np.log10(v) - LOG_LO) * LOG_PER_DEC).astype(np.int64)
    return np.clip(i, 0, LOG_NB - 1)


class LogHist:
    """Streaming histogram of a numeric column: zeros, negatives, NaN counted apart, positives log-binned."""
    def __init__(self):
        self.h = np.zeros(LOG_NB, np.int64)
        self.n = self.zero = self.neg = self.nan = 0
        self.sum = 0.0
        self.min, self.max = np.inf, -np.inf

    def add(self, v):
        v = np.asarray(v, np.float64)
        self.n += len(v)
        fin = np.isfinite(v)
        self.nan += int((~fin).sum())
        v = v[fin]
        if not len(v):
            return
        self.zero += int((v == 0).sum())
        self.neg += int((v < 0).sum())
        self.sum += float(v.sum())
        self.min, self.max = min(self.min, float(v.min())), max(self.max, float(v.max()))
        p = v[v > 0]
        if len(p):
            self.h += np.bincount(log_bins(p), minlength=LOG_NB)

    def quantile(self, q):
        """Approximate quantile of the POSITIVE values (bin centre, geometric)."""
        c = np.cumsum(self.h)
        if not c[-1]:
            return np.nan
        i = int(np.searchsorted(c, q * c[-1]))
        return float(np.sqrt(LOG_EDGES[i] * LOG_EDGES[i + 1]))

    def plot(self, ax, color=BLUE, label=None):
        nz = np.flatnonzero(self.h)
        if not len(nz):
            ax.text(0.5, 0.5, "no positive values", ha="center", va="center", transform=ax.transAxes, color=TEXT2)
            return
        a, b = max(nz[0] - 2, 0), min(nz[-1] + 3, LOG_NB)
        ax.stairs(self.h[a:b], LOG_EDGES[a:b + 1], fill=True, color=color, alpha=0.85, label=label)
        ax.set_xscale("log")


class Acc:
    """Sums of small grouped tables (pandas objects with the same index meaning), reduced at the end."""
    def __init__(self):
        self.parts = {}

    def add(self, name, obj):
        self.parts.setdefault(name, []).append(obj)
        if len(self.parts[name]) > 200:
            self.parts[name] = [self.get(name)]

    def get(self, name, how="sum"):
        p = self.parts.get(name)
        if not p:
            return None
        x = pd.concat(p)
        return getattr(x.groupby(level=list(range(x.index.nlevels))), how)()


def conn_keys(col):
    """64-bit key of each conn_id (hash of the text, computed once per distinct id) - as anomaly_kl.py."""
    d = pc.dictionary_encode(col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col)
    h = pd.util.hash_array(np.asarray(d.dictionary.to_pylist(), dtype=object))
    idx = pc.fill_null(d.indices, 0).to_numpy(zero_copy_only=False)
    return h[idx].view(np.int64)


def codes(col, table, norm=None):
    """Global integer codes of a text column (table: value -> code, shared across batches); null -> -1."""
    col = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if not pa.types.is_string(col.type) and not pa.types.is_large_string(col.type):
        col = pc.cast(col, pa.string())
    d = pc.dictionary_encode(col)
    vals = d.dictionary.to_pylist()
    lut = np.array([table.setdefault(norm(v) if norm else v, len(table)) for v in vals] or [-1], np.int64)
    idx = pc.fill_null(d.indices, -1).to_numpy(zero_copy_only=False).astype(np.int64)
    return np.where(idx >= 0, lut[np.maximum(idx, 0)], -1)


def epoch_s(col):
    """Datetime column -> int64 seconds since 1970 (UTC)."""
    col = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if pa.types.is_timestamp(col.type):
        a = pc.cast(col, pa.timestamp("s", tz=col.type.tz), safe=False)
        return pc.fill_null(pc.cast(a, pa.int64()), 0).to_numpy(zero_copy_only=False)
    s = pd.to_datetime(pd.Series(col.to_pylist()), errors="coerce", utc=True)
    return s.dt.tz_localize(None).to_numpy("datetime64[s]").astype(np.int64)


def num(col, n):
    if col is None:
        return np.zeros(n, np.float64)
    return pd.to_numeric(pd.Series(col.to_numpy(zero_copy_only=False)), errors="coerce").to_numpy(np.float64)


def norm_oui(o):
    s = re.sub(r"[^0-9A-Fa-f]", "", str(o or ""))
    return ":".join([s[0:2], s[2:4], s[4:6]]).lower() if len(s) >= 6 else (str(o) if o else "")


_VENDOR_SUFFIX = re.compile(
    r"[,.]?\s+(inc|inc\.|incorporated|corp|corp\.|corporation|co\.?,? ?ltd\.?|co\.|ltd\.?|limited|llc|"
    r"gmbh|s\.?a\.?|s\.?p\.?a\.?|b\.?v\.?|ag|plc|technology|technologies|electronics|international)\.?$",
    re.IGNORECASE)


class Vendors:
    """OUI -> vendor name, like the dashboard: override CSV, randomized-MAC bit, IEEE registry (netaddr)."""
    def __init__(self, csv_path):
        self.ov = {}
        if csv_path and os.path.exists(csv_path):
            try:
                d = pd.read_csv(csv_path, dtype=str)
                self.ov = {re.sub(r"[^0-9A-Fa-f]", "", str(o))[:6].upper(): str(v).strip()
                           for o, v in zip(d[d.columns[0]], d[d.columns[-1]]) if str(o).strip()}
            except Exception:
                pass
        try:
            from netaddr import OUI
            self.OUI = OUI
        except Exception:
            self.OUI = None
        self.cache = {}

    def __call__(self, oui):
        if oui in self.cache:
            return self.cache[oui]
        key = re.sub(r"[^0-9A-Fa-f]", "", str(oui or ""))[:6].upper()
        v = ""
        if len(key) < 6:
            v = "unknown"
        elif key in self.ov:
            v = self.ov[key]
        elif int(key[:2], 16) & 0b10:
            v = "randomized MAC"
        elif self.OUI is not None:
            try:
                v = str(self.OUI(key).registration().org)
                for _ in range(3):
                    v2 = _VENDOR_SUFFIX.sub("", v).strip(" ,.")
                    if v2 == v:
                        break
                    v = v2
            except Exception:
                v = "unknown vendor"
        else:
            v = "unknown vendor"
        v = v if len(v) <= 26 else v[:25] + "…"
        self.cache[oui] = v
        return v

    def label(self, oui):
        return f"{oui} · {self(oui)}"


def fmt_int(x):
    try:
        return f"{int(x):,}"
    except (TypeError, ValueError):
        return "-"


def fmt_bytes(b):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if abs(b) < 1024 or u == "TB":
            return f"{b:,.1f} {u}"
        b /= 1024.0


def fmt_minutes(m):
    if not np.isfinite(m):
        return "-"
    if m < 60:
        return f"{m:.0f} min"
    if m < 2880:
        return f"{round(m / 60, 1):g} h"
    return f"{round(m / 1440, 1):g} days"


def style(ax, title=None, xlabel=None, ylabel=None, grid="y"):
    if title:
        ax.set_title(title, fontsize=10.5, loc="left", color="#191919")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=TEXT2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=TEXT2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(labelsize=8, colors=TEXT2)
    if grid:
        ax.grid(axis=grid, color="#eeeeee", linewidth=0.8)
        ax.set_axisbelow(True)


# --------------------------------------------------------------------------- #
# Report                                                                       #
# --------------------------------------------------------------------------- #
class Report:
    def __init__(self, out):
        self.out = out
        self.png = os.path.join(out, "png")
        self.csv = os.path.join(out, "tables")
        os.makedirs(self.png, exist_ok=True)
        os.makedirs(self.csv, exist_ok=True)
        self.sections = []
        self.summary = {}

    def section(self, title):
        self.sections.append({"title": title, "items": []})

    def text(self, t):
        self.sections[-1]["items"].append(("p", t))

    def note(self, t):
        self.sections[-1]["items"].append(("note", t))

    def kpis(self, pairs):
        self.sections[-1]["items"].append(("kpi", pairs))

    def table(self, df, name=None, caption=None, max_rows=30, index=False):
        if df is None or not len(df):
            return
        if name:
            df.to_csv(os.path.join(self.csv, name + ".csv"), index=index)
        self.sections[-1]["items"].append(("table", (df.head(max_rows), caption, index, name, len(df))))

    def fig(self, fig, name, caption=None):
        fig.savefig(os.path.join(self.png, name + ".png"), dpi=110, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        self.sections[-1]["items"].append(("img", (name, caption)))

    def write(self, title, intro):
        css = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:#191919;max-width:1180px;margin:24px auto;padding:0 18px;line-height:1.45}
h1{font-size:24px;margin-bottom:4px} h2{font-size:19px;margin-top:38px;border-bottom:1px solid #e5e5e5;padding-bottom:5px}
p{font-size:14px} .note{font-size:13px;color:#666;background:#f6f7f9;border-left:3px solid #257de0;padding:6px 10px}
.kpis{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0}.kpi{border:1px solid #e5e5e5;border-radius:8px;padding:8px 12px;min-width:140px}
.kpi b{display:block;font-size:19px}.kpi span{font-size:12px;color:#666}
table{border-collapse:collapse;font-size:12.5px;margin:8px 0}th,td{border-bottom:1px solid #eee;padding:3px 9px;text-align:right}
th{background:#fafafa;font-weight:600}td:first-child,th:first-child{text-align:left}
figure{margin:14px 0}figure img{max-width:100%;border:1px solid #f0f0f0}figcaption,.cap{font-size:12.5px;color:#666}
nav a{margin-right:12px;font-size:13px}
"""
        parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
                 f"<style>{css}</style></head><body><h1>{html.escape(title)}</h1><p>{intro}</p><nav>"]
        for i, s in enumerate(self.sections):
            parts.append(f"<a href='#s{i}'>{html.escape(s['title'])}</a>")
        parts.append("</nav>")
        for i, s in enumerate(self.sections):
            parts.append(f"<h2 id='s{i}'>{html.escape(s['title'])}</h2>")
            for kind, v in s["items"]:
                if kind == "p":
                    parts.append(f"<p>{v}</p>")
                elif kind == "note":
                    parts.append(f"<p class='note'>{v}</p>")
                elif kind == "kpi":
                    parts.append("<div class='kpis'>" + "".join(
                        f"<div class='kpi'><b>{html.escape(str(b))}</b><span>{html.escape(a)}</span></div>"
                        for a, b in v) + "</div>")
                elif kind == "table":
                    df, cap, index, name, n = v
                    if cap:
                        parts.append(f"<p class='cap'>{cap}</p>")
                    parts.append(df.to_html(index=index, border=0, na_rep="-",
                                            float_format=lambda x: f"{x:,.3g}" if abs(x) < 1e4 else f"{x:,.0f}"))
                    if name and n > len(df):
                        parts.append(f"<p class='cap'>first {len(df)} of {n:,} rows; all in tables/{name}.csv</p>")
                elif kind == "img":
                    name, cap = v
                    parts.append(f"<figure><img src='png/{name}.png' alt='{html.escape(name)}'>"
                                 + (f"<figcaption>{cap}</figcaption>" if cap else "") + "</figure>")
        parts.append("</body></html>")
        with open(os.path.join(self.out, "report.html"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(parts))
        with open(os.path.join(self.out, "summary.json"), "w") as fh:
            json.dump(self.summary, fh, indent=1, default=str)


# --------------------------------------------------------------------------- #
# Flow feature files (new_data_aggregated_*.parquet)                           #
# --------------------------------------------------------------------------- #
FLOW_AGG = {"tmin": "min", "tmax": "max", "n": "sum", "pk": "sum", "fp": "sum", "bp": "sum",
            "fb": "sum", "bb": "sum", "r": "first", "o": "first", "pr": "first", "sp": "first",
            "dp": "first", "iot": "first", "cd": "first", "ech": "max"}


class FlowProfile:
    """One streaming pass over a flow features parquet. Row-level statistics are exact; flow-level ones
    are exact as long as each router's rows are contiguous in the file (what the extractor and the
    pipeline write); a router seen again later is reported."""

    def __init__(self, path, args):
        self.path, self.args = path, args
        self.pf = pq.ParquetFile(path)
        self.names = self.pf.schema_arrow.names
        self.total_rows = self.pf.metadata.num_rows
        self.routers, self.ouis, self.protos, self.cdirs = {}, {}, {}, {}
        self.chan = [c for c in NUM_CHANNELS if c in self.names]
        self.hist = {c: LogHist() for c in self.chan}
        self.colq = {c: {"null": 0, "empty": 0} for c in self.names}
        self.acc = Acc()
        self.rows = 0
        self.bin_s = None
        self.rng = np.random.default_rng(0)
        self.row_sample = []
        self.flow_sample = None
        self.k_thresh = np.iinfo(np.int64).max
        self.pending = None
        self.finalized = set()
        self.reappeared = set()
        self.hours = []                     # unique router*1e7 + hour
        self.weekhour = np.zeros((7, 24), np.float64)
        self.lg = np.zeros((5, 5), np.float64)   # flows, packets, bytes, flows on 443, rows
        self.fine = np.zeros((len(FINE_EDGES_MIN) + 1, 3), np.float64)   # flows, packets, bytes
        self.fine_by, self.lg_by, self.elig_by = {}, {}, {}             # the same counts at other bin sizes
        self.fh = {k: LogHist() for k in ("dur", "pk", "by", "n")}
        self.fill = np.zeros(50, np.int64)
        self.elig = {}
        self.n_flows = 0
        # the same flow counts without the HTTP / QUIC flows (src or dst port in --web-ports)
        self.web_ports = list(getattr(args, "web_ports", [80, 443]))
        self.nw = {"flows": 0, "rows": 0.0, "packets": 0.0, "bytes": 0.0, "dur": 0.0, "elig": {},
                   "lg": np.zeros((5, 4), np.float64),                          # flows, packets, bytes, rows
                   "fine": np.zeros((len(FINE_EDGES_MIN) + 1, 3), np.float64),  # flows, packets, bytes
                   "lg_by": {}}

    # ---- pass ----
    def run(self):
        a = self.args
        cols = [c for c in META_COLS + self.chan if c in self.names]
        missing = [c for c in ("conn_id", "datetime") if c not in self.names]
        if missing:
            raise SystemExit(f"{os.path.basename(self.path)}: required column(s) missing: {missing}")
        limit = a.max_rows or self.total_rows
        p_row = min(1.0, a.sample_rows / max(1, min(limit, self.total_rows)))
        t0 = time.time()
        for b in self.pf.iter_batches(batch_size=a.batch_rows, columns=cols):
            if self.rows >= limit:
                break
            t = pa.Table.from_batches([b])
            if self.rows + len(t) > limit:
                t = t.slice(0, limit - self.rows)
            self._batch(t, p_row)
            self.rows += len(t)
            if self.rows // a.batch_rows % 20 == 0 or self.rows >= limit:
                el = time.time() - t0
                eta = el / self.rows * (min(limit, self.total_rows) - self.rows)
                log(f"  {self.rows:,} / {min(limit, self.total_rows):,} rows, {len(self.routers):,} routers, "
                    f"{self.n_flows:,} flows done ({el:.0f}s, ~{eta:.0f}s left)")
        if self.pending is not None and len(self.pending):
            self._finalize(self.pending)
        self.pending = None
        return self

    def _batch(self, t, p_row):
        n = len(t)
        for c in t.column_names:
            col = t.column(c)
            self.colq[c]["null"] += col.null_count
            if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
                self.colq[c]["empty"] += int(pc.sum(pc.equal(col, "")).as_py() or 0)
        ts = epoch_s(t.column("datetime"))
        if self.bin_s is None:
            u = np.unique(ts[ts > 0])[:100000]
            g = int(np.gcd.reduce(u)) if len(u) else 300
            self.bin_s = g if 0 < g <= 3600 else 300
        keys = conn_keys(t.column("conn_id"))
        g = lambda c: t.column(c) if c in t.column_names else None              # noqa: E731
        r = codes(g("router"), self.routers) if g("router") is not None else \
            codes(pc.utf8_slice_codeunits(t.column("conn_id"), 0, 12), self.routers)
        o = codes(g("oui"), self.ouis, norm_oui) if g("oui") is not None else np.full(n, -1)
        pr = codes(g("protocol"), self.protos, lambda v: str(v).lower()) if g("protocol") is not None \
            else np.full(n, -1)
        cd = codes(g("conn_direction"), self.cdirs) if g("conn_direction") is not None else np.full(n, -1)
        x = {c: num(t.column(c), n) for c in self.chan}
        for c, v in x.items():
            self.hist[c].add(v)
        pk = x.get("packet_count", x.get("fwd_packet_count", np.zeros(n)) + x.get("bwd_packet_count", np.zeros(n)))
        by = x.get("fwd_bytes", np.zeros(n)) + x.get("bwd_bytes", np.zeros(n))
        pk0, by0 = np.nan_to_num(pk), np.nan_to_num(by)

        # time: per hour totals, per router x day rows, per router active hours, weekday x hour packets
        hour = ts // 3600
        uh, inv = np.unique(hour, return_inverse=True)
        self.acc.add("hour", pd.DataFrame({"rows": np.bincount(inv), "packets": np.bincount(inv, pk0),
                                           "bytes": np.bincount(inv, by0)}, index=uh))
        rd = r * 1_000_000 + ts // 86400
        u, c = np.unique(rd, return_counts=True)
        self.acc.add("rday", pd.Series(c, index=u))
        self.hours.append(np.unique(r * 10_000_000 + hour))
        if sum(len(h) for h in self.hours) > 5_000_000:
            self.hours = [np.unique(np.concatenate(self.hours))]
        wd = (ts // 86400 + 3) % 7
        self.weekhour += np.bincount(wd * 24 + hour % 24, weights=pk0, minlength=168).reshape(7, 24)

        # row sample
        m = self.rng.random(n) < p_row
        if m.any():
            d = pd.DataFrame({c: x[c][m].astype(np.float32) for c in self.chan})
            d["r"], d["o"] = r[m], o[m]
            self.row_sample.append(d)

        # per-flow partial aggregates
        df = pd.DataFrame({"k": keys, "tmin": ts, "tmax": ts, "n": 1, "pk": pk0,
                           "fp": np.nan_to_num(x.get("fwd_packet_count", np.zeros(n))),
                           "bp": np.nan_to_num(x.get("bwd_packet_count", np.zeros(n))),
                           "fb": np.nan_to_num(x.get("fwd_bytes", np.zeros(n))),
                           "bb": np.nan_to_num(x.get("bwd_bytes", np.zeros(n))),
                           "r": r, "o": o, "pr": pr,
                           "sp": np.nan_to_num(num(g("src_port"), n), nan=-1).astype(np.int64),
                           "dp": np.nan_to_num(num(g("dst_port"), n), nan=-1).astype(np.int64),
                           "iot": np.nan_to_num(num(g("is_iot"), n), nan=-1).astype(np.int64),
                           "cd": cd, "ech": np.nan_to_num(num(g("has_ech"), n)).astype(np.int64)})
        agg = df.groupby("k", sort=False).agg(FLOW_AGG)
        del df
        seen = set(np.unique(r).tolist())
        again = seen & self.finalized
        if again:
            self.reappeared |= again
        pend = agg if self.pending is None else pd.concat([self.pending, agg])
        if self.pending is not None and pend.index.has_duplicates:
            pend = pend.groupby(level=0, sort=False).agg(FLOW_AGG)
        tail = int(r[-1])
        done = pend["r"].to_numpy() != tail
        if done.any():
            self._finalize(pend[done])
            self.finalized |= set(np.unique(pend["r"].to_numpy()[done]).tolist())
            pend = pend[~done]
        self.pending = pend

    def _finalize(self, F):
        """Fold the finished flows (one or more complete routers) into the flow-level statistics."""
        b = self.bin_s
        span = (F["tmax"].to_numpy() - F["tmin"].to_numpy()) // b + 1
        dur = span * b / 60.0
        n = F["n"].to_numpy()
        pk, by = F["pk"].to_numpy(), (F["fb"] + F["bb"]).to_numpy()
        is443 = ((F["sp"] == 443) | (F["dp"] == 443)).to_numpy()
        lg = np.searchsorted(EDGES_MIN, dur, side="right")
        self.n_flows += len(F)
        self.fh["dur"].add(dur)
        self.fh["pk"].add(pk)
        self.fh["by"].add(by)
        self.fh["n"].add(n)
        self.fill += np.bincount(np.minimum((n / span * 50).astype(np.int64), 49), minlength=50)
        for j, w in enumerate((None, pk, by, is443.astype(float), n)):
            self.lg[:, j] += np.bincount(lg, weights=w, minlength=5)
        fi = np.searchsorted(FINE_EDGES_MIN, dur, side="right")
        t0_, t1_ = F["tmin"].to_numpy(), F["tmax"].to_numpy()
        for bm in self.args.bin_sizes:                   # exact for multiples of the file's bin (bins are aligned)
            bs = int(round(bm * 60))
            if bs < b or bs % b:
                continue
            sp = t1_ // bs - t0_ // bs + 1
            d_ = sp * bm
            f_ = self.fine_by.setdefault(bm, np.zeros(len(FINE_EDGES_MIN) + 1, np.int64))
            f_ += np.bincount(np.searchsorted(FINE_EDGES_MIN, d_, side="right"), minlength=len(f_))
            l_ = self.lg_by.setdefault(bm, np.zeros(5, np.int64))
            l_ += np.bincount(np.searchsorted(EDGES_MIN, d_, side="right"), minlength=5)
            e_ = self.elig_by.setdefault(bm, {"2": 0, "12": 0, "60": 0})
            for k in e_:
                e_[k] += int((sp >= int(k)).sum())
        for j, w in enumerate((None, pk, by)):
            self.fine[:, j] += np.bincount(fi, weights=w, minlength=len(FINE_EDGES_MIN) + 1)
        for k, v in {"span>=2": span >= 2, "span>=12": span >= 12, "span>=60": span >= 60,
                     "dur>=10min": dur >= 10, "dur>=60min": dur >= 60}.items():
            self.elig[k] = self.elig.get(k, 0) + int(v.sum())
        # -- without HTTP / QUIC: flows whose src or dst port is not in --web-ports
        web = (F["sp"].isin(self.web_ports) | F["dp"].isin(self.web_ports)).to_numpy()
        keep = ~web
        W = self.nw
        W["flows"] += int(keep.sum())
        W["rows"] += float(n[keep].sum())
        W["packets"] += float(pk[keep].sum())
        W["bytes"] += float(by[keep].sum())
        W["dur"] += float(dur[keep].sum())
        for k, v in {"span>=2": span >= 2, "span>=12": span >= 12, "span>=60": span >= 60,
                     "dur>=10min": dur >= 10, "dur>=60min": dur >= 60}.items():
            W["elig"][k] = W["elig"].get(k, 0) + int((v & keep).sum())
        for j, w in enumerate((None, pk, by, n)):
            W["lg"][:, j] += np.bincount(lg[keep], weights=None if w is None else w[keep], minlength=5)
        for j, w in enumerate((None, pk, by)):
            W["fine"][:, j] += np.bincount(fi[keep], weights=None if w is None else w[keep],
                                           minlength=len(FINE_EDGES_MIN) + 1)
        for bm in self.args.bin_sizes:
            bs = int(round(bm * 60))
            if bs < b or bs % b:
                continue
            sp_ = (t1_ // bs - t0_ // bs + 1)[keep]
            l_ = W["lg_by"].setdefault(bm, np.zeros(5, np.int64))
            l_ += np.bincount(np.searchsorted(EDGES_MIN, sp_ * bm, side="right"), minlength=5)
        f = pd.DataFrame({"r": F["r"].to_numpy(), "o": F["o"].to_numpy(), "pr": F["pr"].to_numpy(),
                          "lg": lg, "flows": 1, "rows": n, "packets": pk, "bytes": by,
                          "f10": (dur >= 10).astype(int), "f60": (dur >= 60).astype(int),
                          "f443": is443.astype(int), "dur": dur, "tmin": F["tmin"].to_numpy(),
                          "tmax": F["tmax"].to_numpy()})
        sums = ["flows", "rows", "packets", "bytes", "f10", "f60", "f443", "dur"]
        gr = f.groupby("r")
        pr = gr[sums].sum()
        pr["ouis"] = gr["o"].nunique()
        pr["first"], pr["last"] = gr["tmin"].min(), gr["tmax"].max()
        self.acc.add("router", pr)
        self.acc.add("oui", f.groupby("o")[sums].sum())
        self.acc.add("oui_router", f.groupby(["o", "r"])["flows"].sum())
        self.acc.add("proto", f.groupby("pr")[["flows", "packets", "bytes"]].sum())
        self.acc.add("lg_proto", f.groupby(["lg", "pr"])["flows"].sum())
        fk = f[keep]
        self.acc.add("nw_router", fk.groupby("r")["flows"].sum())
        self.acc.add("nw_oui", fk.groupby("o")[["flows", "packets", "f10"]].sum())
        self.acc.add("nw_proto", fk.groupby("pr")[["flows", "packets", "bytes"]].sum())
        self.acc.add("web_proto_port", F.loc[web].assign(flows=1, packets=pk[web], port=np.where(
            F["dp"].isin(self.web_ports).to_numpy()[web], F["dp"].to_numpy()[web], F["sp"].to_numpy()[web])
        ).groupby(["pr", "port"])[["flows", "packets"]].sum())
        self.acc.add("dport", F.assign(flows=1, packets=pk).groupby("dp")[["flows", "packets"]].sum())
        self.acc.add("sport", F.assign(flows=1).groupby("sp")["flows"].sum())
        self.acc.add("cdir", F.assign(flows=1).groupby("cd")["flows"].sum())
        self.acc.add("iot", F.assign(flows=1).groupby("iot")["flows"].sum())
        self.acc.add("ech", F.assign(flows=1).groupby("ech")["flows"].sum())
        # bottom-k sample of flows by key hash = uniform random sample, independent of order
        k = F.index.to_numpy()
        m = k < self.k_thresh
        if m.any():
            s = pd.DataFrame({"k": k[m], "dur": dur[m], "span": span[m], "n": n[m], "pk": pk[m], "by": by[m],
                              "fp": F["fp"].to_numpy()[m], "bp": F["bp"].to_numpy()[m],
                              "fb": F["fb"].to_numpy()[m], "bb": F["bb"].to_numpy()[m],
                              "r": F["r"].to_numpy()[m], "o": F["o"].to_numpy()[m], "pr": F["pr"].to_numpy()[m],
                              "dp": F["dp"].to_numpy()[m], "is443": is443[m], "lg": lg[m]})
            self.flow_sample = s if self.flow_sample is None else pd.concat([self.flow_sample, s], ignore_index=True)
            if len(self.flow_sample) > 2 * self.args.sample_flows:
                self.flow_sample = self.flow_sample.nsmallest(self.args.sample_flows, "k").reset_index(drop=True)
                self.k_thresh = int(self.flow_sample["k"].max())

    # ---- report: without HTTP / QUIC ----
    def report_no_web(self, R, V, tag, lgt, ft, labs, keep, pname, oname, pr_all):
        """The main flow counts again without the flows on the HTTP / QUIC ports (src or dst port in
        --web-ports, default 80 and 443: HTTP, HTTPS over TCP and QUIC over UDP), next to all flows."""
        W = self.nw
        ports = ", ".join(str(p) for p in self.web_ports)
        R.text(f"<b>Without HTTP / QUIC.</b> The same counts without the flows whose source or destination port is "
               f"{ports} (HTTP, HTTPS over TCP and QUIC over UDP; --web-ports). The KL runs drop the same flows with "
               f"--exclude-ports.")

        def pct(a_, b_):
            return 100.0 * a_ / b_ if b_ else np.nan
        hours = self.acc.get("hour")
        tot_pk = float(hours["packets"].sum()) if hours is not None else 0.0
        tot_by = float(self.lg[:, 2].sum())
        nwr = self.acc.get("nw_router")
        nwo = self.acc.get("nw_oui")
        n_r = int((nwr > 0).sum()) if nwr is not None else 0
        n_o = int((nwo["flows"] > 0).sum()) if nwo is not None else 0
        rows = [("flows", self.n_flows, W["flows"]), ("rows (flow x bin)", self.rows, W["rows"]),
                ("packets", tot_pk, W["packets"]), ("bytes", tot_by, W["bytes"]),
                ("routers", len(self.routers), n_r), ("device makers (OUI)", len(self.ouis), n_o)]
        for k, lab_ in (("span>=2", "span >= 2 bins"), ("span>=12", "span >= 12 bins"),
                        ("span>=60", "span >= 60 bins"), ("dur>=10min", "duration >= 10 min"),
                        ("dur>=60min", "duration >= 1 h")):
            rows.append((f"flows, {lab_}", self.elig.get(k, 0), W["elig"].get(k, 0)))
        cmp_ = pd.DataFrame(rows, columns=["", "all flows", "without HTTP / QUIC"])
        cmp_["% kept"] = [pct(b_, a_) for a_, b_ in zip(cmp_["all flows"], cmp_["without HTTP / QUIC"])]
        dur_all = float((pr_all["dur"].sum() / max(1, pr_all["flows"].sum()))) if pr_all is not None else np.nan
        cmp_.loc[len(cmp_)] = ["mean flow duration (min)", dur_all, W["dur"] / max(1, W["flows"]), np.nan]
        R.table(cmp_, f"{tag}_no_web_summary", f"All flows vs. without the HTTP / QUIC flows (ports {ports}).")

        lw = pd.DataFrame(W["lg"], index=LG_LABELS, columns=["flows", "packets", "bytes", "rows"])
        t = pd.DataFrame({"length group": LG_LABELS, "flows (all)": lgt["flows"].to_numpy(),
                          "flows without HTTP / QUIC": lw["flows"].to_numpy()})
        t["% kept"] = 100 * t["flows without HTTP / QUIC"] / t["flows (all)"].where(t["flows (all)"] > 0)
        t["% flows"] = 100 * lw["flows"].to_numpy() / max(1, lw["flows"].sum())
        t["packets"] = lw["packets"].to_numpy()
        t["% packets"] = 100 * lw["packets"].to_numpy() / max(1, lw["packets"].sum())
        t["rows per flow"] = lw["rows"].to_numpy() / lw["flows"].where(lw["flows"] > 0).to_numpy()
        R.table(t, f"{tag}_no_web_length_groups", "Length groups (30 / 120 / 480 / 1440 min) without HTTP / QUIC.")

        fw = pd.DataFrame(W["fine"][keep], columns=["flows", "packets", "bytes"],
                          index=[labs[i] for i in keep])
        d = pd.DataFrame({"duration": list(ft.index), "flows (all)": ft["flows"].to_numpy(),
                          "flows without HTTP / QUIC": fw["flows"].astype(np.int64).to_numpy()})
        d["% kept"] = 100 * d["flows without HTTP / QUIC"] / d["flows (all)"].where(d["flows (all)"] > 0)
        d["% flows"] = 100 * fw["flows"].to_numpy() / max(1, fw["flows"].sum())
        d["cumulative % flows"] = d["% flows"].cumsum()
        d["% packets"] = 100 * fw["packets"].to_numpy() / max(1, fw["packets"].sum())
        R.table(d, f"{tag}_no_web_flows_per_duration", "Number of flows per duration interval without HTTP / QUIC "
                "(lower edge included, upper edge excluded).", max_rows=40)
        if W["lg_by"]:
            bins_ = sorted(W["lg_by"])
            lb = pd.DataFrame({f"{b_:g}-min bins": W["lg_by"][b_] for b_ in bins_},
                              index=pd.Index(LG_LABELS, name="length group")).astype(np.int64)
            R.table(lb.reset_index(), f"{tag}_no_web_length_groups_by_bin",
                    "Flows per length group at each bin size, without HTTP / QUIC.")

        fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
        x = np.arange(5)
        axs[0].bar(x - 0.2, t["flows (all)"], 0.38, color=GREY, label="all flows")
        axs[0].bar(x + 0.2, t["flows without HTTP / QUIC"], 0.38, color=BLUE, label="without HTTP / QUIC")
        axs[0].set_yscale("log")
        axs[0].set_xticks(x, LG_LABELS, rotation=20, fontsize=7.5)
        axs[0].legend(fontsize=8, frameon=False)
        style(axs[0], "Flows per length group", None, "flows (log)")
        k_ = t["% kept"].fillna(0).to_numpy()
        axs[1].bar(x, k_, color=AQUA, width=0.6)
        for i, v in enumerate(k_):
            axs[1].text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=8, color=TEXT2)
        axs[1].set_xticks(x, LG_LABELS, rotation=20, fontsize=7.5)
        axs[1].set_ylim(0, 105)
        style(axs[1], "Share of the flows kept without HTTP / QUIC", None, "% of flows")
        fig.tight_layout()
        R.fig(fig, f"{tag}_no_web", f"Flows on ports {ports} removed.")

        wp = self.acc.get("web_proto_port")
        if wp is not None and len(wp):
            wp = wp.reset_index()
            wp["protocol"] = [pname(c) for c in wp["pr"]]
            wp["% of all flows"] = 100 * wp["flows"] / max(1, self.n_flows)
            wp = wp.sort_values("flows", ascending=False)[["protocol", "port", "flows", "packets", "% of all flows"]]
            R.table(wp, f"{tag}_web_removed", "The flows removed, by protocol and port (UDP 443 = QUIC).")
        pt = self.acc.get("nw_proto")
        if pt is not None and len(pt):
            pt = pt.sort_values("flows", ascending=False)
            pt.index = [pname(c) for c in pt.index]
            for c in ("flows", "packets", "bytes"):
                pt[f"% {c}"] = 100 * pt[c] / max(1, pt[c].sum())
            pt.index.name = "protocol"
            R.table(pt.reset_index(), f"{tag}_no_web_protocols", "Protocol mix without HTTP / QUIC.")
        if nwo is not None and len(nwo):
            po_all = self.acc.get("oui")
            nwo = nwo[nwo["flows"] > 0].sort_values("flows", ascending=False)
            names_ = [oname(c) for c in nwo.index]
            allf = po_all["flows"].reindex(nwo.index).to_numpy() if po_all is not None else np.nan
            out = pd.DataFrame({"oui": names_, "vendor": [V(o) for o in names_],
                                "flows without HTTP / QUIC": nwo["flows"].astype(int).to_numpy(),
                                "% flows": 100 * nwo["flows"].to_numpy() / max(1, nwo["flows"].sum()),
                                "flows (all)": allf, "% kept": 100 * nwo["flows"].to_numpy() / allf,
                                "flows >= 10 min": nwo["f10"].astype(int).to_numpy(),
                                "packets": nwo["packets"].to_numpy()})
            R.table(out, f"{tag}_no_web_per_oui", "Per device maker (OUI) without HTTP / QUIC, most flows first.",
                    max_rows=25)
        R.summary[tag]["no_web"] = {
            "ports": self.web_ports, "flows": W["flows"], "share_flows": W["flows"] / max(1, self.n_flows),
            "packets": W["packets"], "share_packets": W["packets"] / tot_pk if tot_pk else None,
            "routers": n_r, "ouis": n_o,
            "flows_per_length_group": dict(zip(LG_LABELS, lw["flows"].astype(int).tolist()))}

    # ---- report ----
    def report(self, R, V, tag, label):
        a = self.args
        name = os.path.basename(self.path)
        bmin = self.bin_s / 60.0
        inv_r = {v: k for k, v in self.routers.items()}
        inv_o = {v: k for k, v in self.ouis.items()}
        inv_p = {v: k for k, v in self.protos.items()}
        inv_c = {v: k for k, v in self.cdirs.items()}
        rname = lambda c: str(inv_r.get(c, "?"))[:12]                         # noqa: E731
        oname = lambda c: inv_o.get(c, "(none)") or "(none)"                   # noqa: E731
        pname = lambda c: inv_p.get(c, "(none)") or "(none)"                   # noqa: E731
        hours = self.acc.get("hour")
        t_first = pd.to_datetime(hours.index.min() * 3600, unit="s") if hours is not None else None
        t_last = pd.to_datetime((hours.index.max() + 1) * 3600, unit="s") if hours is not None else None
        tot_pk = float(hours["packets"].sum()) if hours is not None else 0.0
        partial = self.rows < self.total_rows

        R.section(f"Flow features · {label} bins")
        R.text(f"File <b>{html.escape(name)}</b>: {fmt_bytes(os.path.getsize(self.path))}, "
               f"{self.pf.metadata.num_row_groups:,} row groups, {len(self.names)} columns, bin = "
               f"{self.bin_s} s. One row = one flow (connection) in one {bmin:g}-minute bin with traffic.")
        if partial:
            R.note(f"Quick look: only the first {self.rows:,} of {self.total_rows:,} rows were read (--max-rows), "
                   f"so the routers near the start of the file are over-represented.")
        R.kpis([("rows read", fmt_int(self.rows)), ("flows", fmt_int(self.n_flows)),
                ("routers", fmt_int(len(self.routers))), ("device makers (OUI)", fmt_int(len(self.ouis))),
                ("packets", f"{tot_pk:,.0f}"),
                ("first bin (UTC)", str(t_first)[:16] if t_first is not None else "-"),
                ("last bin (UTC)", str(t_last)[:16] if t_last is not None else "-"),
                ("rows per flow (mean)", f"{self.rows / max(1, self.n_flows):.2f}")])
        R.summary[tag] = {"file": name, "rows": self.rows, "rows_in_file": self.total_rows, "flows": self.n_flows,
                          "routers": len(self.routers), "ouis": len(self.ouis), "packets": tot_pk,
                          "bin_s": self.bin_s, "first": str(t_first), "last": str(t_last),
                          "routers_not_contiguous": len(self.reappeared)}
        if self.reappeared:
            R.note(f"{len(self.reappeared)} router(s) appear in more than one place of the file; a flow of such a "
                   f"router that is split across the places is counted as two flows. Row statistics are exact.")

        # -- column quality
        rows = []
        for c in self.names:
            q = self.colq[c]
            h = self.hist.get(c)
            rows.append({"column": c, "type": str(self.pf.schema_arrow.field(c).type),
                         "missing": h.nan if h else q["null"],
                         "missing %": 100.0 * (h.nan if h else q["null"]) / max(1, self.rows),
                         "empty text": q["empty"] if self.pf.schema_arrow.field(c).type in
                         (pa.string(), pa.large_string()) else None,
                         "zero %": 100.0 * h.zero / max(1, h.n) if h else None,
                         "negative": h.neg if h else None,
                         "min": h.min if h and np.isfinite(h.min) else None,
                         "median (>0)": h.quantile(0.5) if h else None,
                         "p99 (>0)": h.quantile(0.99) if h else None,
                         "max": h.max if h and np.isfinite(h.max) else None,
                         "mean": h.sum / max(1, h.n - h.nan) if h else None})
        cq = pd.DataFrame(rows)
        R.table(cq, f"{tag}_column_quality", "Column quality. 'missing' = null or NaN; zero % and quantiles over "
                "all rows read (quantiles from a log histogram, ~12% precision).", max_rows=60)
        if self.chan:
            fig, ax = plt.subplots(figsize=(9, 0.32 * len(self.chan) + 1.2))
            z = [100.0 * self.hist[c].zero / max(1, self.hist[c].n) for c in self.chan]
            ax.barh(self.chan[::-1], z[::-1], color=BLUE, height=0.6)
            for i, v in enumerate(z[::-1]):
                ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8, color=TEXT2)
            ax.set_xlim(0, 105)
            style(ax, "Share of rows where the channel is 0", "% of rows", grid="x")
            R.fig(fig, f"{tag}_zero_share", "A zero IAT means fewer than two packets of that direction in the bin; "
                  "a zero mean size means no packet of that direction in the bin.")

            # -- channel distributions
            nc = len(self.chan)
            cols = 3
            rws = int(np.ceil(nc / cols))
            fig, axs = plt.subplots(rws, cols, figsize=(12, 2.4 * rws))
            for ax, c in zip(np.ravel(axs), self.chan):
                self.hist[c].plot(ax, color=ORANGE if c in KL_CHANNELS else BLUE)
                style(ax, f"{c}   (zero {100 * self.hist[c].zero / max(1, self.hist[c].n):.0f}%)")
                ax.tick_params(labelsize=7)
            for ax in np.ravel(axs)[nc:]:
                ax.axis("off")
            fig.tight_layout()
            R.fig(fig, f"{tag}_channels", "Distribution of each channel over all rows, non-zero values, log x axis "
                  "(orange = the channels the KL runs use). Sizes in bytes, IAT in seconds.")

        # -- correlation (row sample)
        if self.row_sample:
            S = pd.concat(self.row_sample, ignore_index=True)
            if len(self.chan) > 1 and len(S) > 10:
                cm = np.log1p(S[self.chan].clip(lower=0).astype(np.float64)).rank().corr()
                fig, ax = plt.subplots(figsize=(7.5, 6.3))
                im = ax.imshow(cm.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
                ax.set_xticks(range(len(self.chan)), self.chan, rotation=60, ha="right", fontsize=7.5)
                ax.set_yticks(range(len(self.chan)), self.chan, fontsize=7.5)
                for i in range(len(self.chan)):
                    for j in range(len(self.chan)):
                        ax.text(j, i, f"{cm.iat[i, j]:.2f}", ha="center", va="center", fontsize=6,
                                color="white" if abs(cm.iat[i, j]) > 0.6 else "#191919")
                fig.colorbar(im, ax=ax, shrink=0.8)
                ax.set_title(f"Spearman correlation between channels ({len(S):,} sampled rows)", fontsize=10, loc="left")
                R.fig(fig, f"{tag}_correlation", "Channels that move together (|r| near 1) carry the same information.")

        # -- time coverage
        if hours is not None and len(hours):
            hd = hours.copy()
            hd.index = pd.to_datetime(hd.index * 3600, unit="s")
            day = hd.resample("1D").sum()
            rday = self.acc.get("rday")
            rr = pd.DataFrame({"r": rday.index // 1_000_000, "day": rday.index % 1_000_000, "rows": rday.to_numpy()})
            active = rr.groupby("day")["r"].nunique()
            active.index = pd.to_datetime(active.index * 86400, unit="s")
            fig, axs = plt.subplots(3, 1, figsize=(12, 7.2), sharex=True)
            axs[0].bar(day.index, day["rows"], width=0.9, color=BLUE)
            style(axs[0], "Rows (flow x bin) per day")
            axs[1].bar(day.index, day["packets"], width=0.9, color=BLUE)
            style(axs[1], "Packets per day")
            axs[2].bar(active.index, active.to_numpy(), width=0.9, color=AQUA)
            style(axs[2], "Routers with traffic per day", "day (UTC)")
            fig.tight_layout()
            R.fig(fig, f"{tag}_per_day", "Volume over time. Days with few routers or a sudden drop point at "
                  "collection gaps rather than real traffic changes.")

            # router x day heatmap (routers by first day)
            first = rr.groupby("r")["day"].min().sort_values()
            order = {rc: i for i, rc in enumerate(first.index)}
            d0, d1 = int(rr["day"].min()), int(rr["day"].max())
            M = np.zeros((len(order), d1 - d0 + 1))
            M[rr["r"].map(order).to_numpy(), rr["day"].to_numpy() - d0] = rr["rows"].to_numpy()
            if M.shape[0] > 600:                                   # pool routers into at most 600 lines
                k = int(np.ceil(M.shape[0] / 600))
                pad = (-M.shape[0]) % k
                M = np.vstack([M, np.zeros((pad, M.shape[1]))]).reshape(-1, k, M.shape[1]).max(axis=1)
            fig, ax = plt.subplots(figsize=(12, 6))
            Mm = np.ma.masked_less_equal(M, 0)
            im = ax.imshow(Mm, aspect="auto", cmap="Blues", norm=LogNorm(vmin=1, vmax=max(2, M.max())),
                           interpolation="nearest",
                           extent=[mdates.date2num(pd.Timestamp(d0 * 86400, unit="s")) - 0.5,
                                   mdates.date2num(pd.Timestamp(d1 * 86400, unit="s")) + 0.5, M.shape[0], 0])
            ax.xaxis_date()
            fig.colorbar(im, ax=ax, label="rows per day", shrink=0.85)
            style(ax, f"Coverage: routers (sorted by first day) x day; white = no rows", "day (UTC)",
                  "routers" + (f" (groups of {k})" if len(order) > 600 else ""), grid=None)
            R.fig(fig, f"{tag}_coverage_heatmap")

            # gaps per router from active hours
            hrs = np.unique(np.concatenate(self.hours)) if self.hours else np.array([], np.int64)
            hr = pd.DataFrame({"r": hrs // 10_000_000, "h": hrs % 10_000_000})
            hr["gap"] = hr.groupby("r")["h"].diff() - 1
            gs = hr.groupby("r").agg(first_h=("h", "min"), last_h=("h", "max"), active_h=("h", "size"),
                                     longest_gap_h=("gap", "max"))
            gs["gaps_ge_6h"] = hr[hr["gap"] >= a.gap_hours].groupby("r").size()
            gs["gaps_ge_24h"] = hr[hr["gap"] >= 24].groupby("r").size()
            gs = gs.fillna(0)
            gs["span_h"] = gs["last_h"] - gs["first_h"] + 1
            gs["coverage %"] = 100.0 * gs["active_h"] / gs["span_h"]
            fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
            axs[0].hist(gs["coverage %"], bins=40, range=(0, 100), color=BLUE)
            style(axs[0], "Hours with traffic / hours between first and last (per router)", "% of hours", "routers")
            lg_ = gs["longest_gap_h"].clip(lower=0)
            axs[1].hist(np.log10(lg_ + 1), bins=40, color=ORANGE)
            ticks = [0, 1, 6, 24, 24 * 7, 24 * 30]
            axs[1].set_xticks(np.log10(np.array(ticks) + 1), ["0", "1 h", "6 h", "1 d", "1 w", "30 d"])
            style(axs[1], "Longest silence per router", "hours without any row", "routers")
            fig.tight_layout()
            R.fig(fig, f"{tag}_gaps", "A silence can be a collection gap or a router with no traffic; the packet "
                  "store section shows gaps between log files, which are collection gaps.")
            global_hours = pd.Series(1, index=hours.index).reindex(range(int(hours.index.min()),
                                                                         int(hours.index.max()) + 1), fill_value=0)
            empty = global_hours[global_hours == 0]
            if len(empty):
                run_id = (np.diff(empty.index.to_numpy(), prepend=-10) != 1).cumsum()
                runs = pd.DataFrame({"h": empty.index.to_numpy(), "run": run_id}).groupby("run")["h"].agg(["min", "max"])
                runs["hours"] = runs["max"] - runs["min"] + 1
                runs = runs.sort_values("hours", ascending=False)
                runs["from (UTC)"] = pd.to_datetime(runs["min"] * 3600, unit="s")
                runs["to (UTC)"] = pd.to_datetime((runs["max"] + 1) * 3600, unit="s")
                R.table(runs[["from (UTC)", "to (UTC)", "hours"]], f"{tag}_global_gaps",
                        f"Hours with no row at all from any router ({len(empty):,} hours in {len(runs)} gaps), "
                        f"longest first.", max_rows=15)
            else:
                R.text("No hour without data between the first and the last row (all routers together).")

            fig, ax = plt.subplots(figsize=(10, 3.2))
            im = ax.imshow(self.weekhour, aspect="auto", cmap="Blues")
            ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], fontsize=8)
            ax.set_xticks(range(24), [str(h) for h in range(24)], fontsize=7)
            fig.colorbar(im, ax=ax, label="packets")
            style(ax, "Packets by weekday and hour of day (UTC)", "hour (UTC)", grid=None)
            R.fig(fig, f"{tag}_weekhour")
        else:
            gs = None

        # -- flows: durations and length groups
        R.text(f"<b>Flows.</b> {self.n_flows:,} flows. Duration = span x {bmin:g} min "
               f"(a flow active in one bin lasts {bmin:g} min).")
        el = {"span >= 2 bins": self.elig.get("span>=2", 0), "span >= 12 bins": self.elig.get("span>=12", 0),
              "span >= 60 bins": self.elig.get("span>=60", 0), "duration >= 10 min": self.elig.get("dur>=10min", 0),
              "duration >= 1 h": self.elig.get("dur>=60min", 0)}
        R.table(pd.DataFrame({"filter": list(el), "flows": list(el.values()),
                              "% of flows": [100.0 * v / max(1, self.n_flows) for v in el.values()]}),
                f"{tag}_min_bins", "How many flows pass the usual --min-bins filters (before --min-packets).")
        lgt = pd.DataFrame(self.lg, index=LG_LABELS, columns=["flows", "packets", "bytes", "flows on 443", "rows"])
        lgt["% flows"] = 100 * lgt["flows"] / max(1, lgt["flows"].sum())
        lgt["% packets"] = 100 * lgt["packets"] / max(1, lgt["packets"].sum())
        lgt["443 share %"] = 100 * lgt["flows on 443"] / lgt["flows"].where(lgt["flows"] > 0)
        lgt["rows per flow"] = lgt["rows"] / lgt["flows"].where(lgt["flows"] > 0)
        lgt.index.name = "length group"
        R.table(lgt.reset_index(), f"{tag}_length_groups",
                "Length groups (edges 30 / 120 / 480 / 1440 min, as anomaly_kl --length-groups).")
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
        self.fh["dur"].plot(axs[0])
        for e in EDGES_MIN:
            axs[0].axvline(e, color=GREY, lw=1, ls="--")
            axs[0].text(e, axs[0].get_ylim()[1] * 0.95, f" {fmt_minutes(e)}", fontsize=7.5, color=TEXT2)
        axs[0].set_yscale("log")
        style(axs[0], "Flow duration (log x, log y)", "minutes", "flows")
        x = np.arange(5)
        axs[1].bar(x - 0.2, lgt["% flows"], 0.38, color=BLUE, label="flows")
        axs[1].bar(x + 0.2, lgt["% packets"], 0.38, color=ORANGE, label="packets")
        axs[1].set_xticks(x, LG_LABELS, rotation=20, fontsize=7.5)
        axs[1].legend(fontsize=8, frameon=False)
        style(axs[1], "Length groups: share of flows and of packets", None, "%")
        fig.tight_layout()
        R.fig(fig, f"{tag}_durations", "Short flows are most of the flows but long flows carry much of the traffic.")

        # -- number of flows per duration interval (fine intervals + the length groups), with counts
        lo = [0.0] + FINE_EDGES_MIN
        hi = FINE_EDGES_MIN + [np.inf]
        labs = [f"< {fmt_minutes(h)}" if l_ == 0 else (f">= {fmt_minutes(l_)}" if np.isinf(h)
                else f"{fmt_minutes(l_)} - {fmt_minutes(h)}") for l_, h in zip(lo, hi)]
        keep = [i for i in range(len(labs)) if hi[i] > bmin]         # nothing is shorter than one bin
        ft = pd.DataFrame(self.fine[keep], columns=["flows", "packets", "bytes"],
                          index=pd.Index([labs[i] for i in keep], name="duration"))
        ft["% flows"] = 100 * ft["flows"] / max(1, ft["flows"].sum())
        ft["cumulative % flows"] = ft["% flows"].cumsum()
        ft["% packets"] = 100 * ft["packets"] / max(1, ft["packets"].sum())
        ft["packets per flow"] = ft["packets"] / ft["flows"].where(ft["flows"] > 0)
        ft["flows"] = ft["flows"].astype(np.int64)
        R.table(ft.reset_index(), f"{tag}_flows_per_duration",
                f"Number of flows per duration interval (lower edge included, upper edge excluded; duration = "
                f"span x {bmin:g} min, so the shortest flow lasts {bmin:g} min).", max_rows=40)
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
        for ax, names_, vals, col in ((axs[0], list(ft.index), ft["flows"].to_numpy(), BLUE),
                                      (axs[1], LG_LABELS, lgt["flows"].to_numpy(), ORANGE)):
            y = np.arange(len(vals))[::-1]
            ax.barh(y, np.maximum(vals, 0), color=col, height=0.65)
            ax.set_xscale("log")
            ax.set_xlim(0.8, max(10, vals.max()) * 8)
            for yi, v in zip(y, vals):
                ax.text(max(v, 0.8) * 1.12, yi, fmt_int(v), va="center", fontsize=7.5, color=TEXT2)
            ax.set_yticks(y, names_, fontsize=8)
        style(axs[0], "Flows per duration interval", "flows (log)", grid="x")
        style(axs[1], "Flows per length group (30 / 120 / 480 / 1440 min)", "flows (log)", grid="x")
        fig.tight_layout()
        R.fig(fig, f"{tag}_flows_per_duration", "Counts next to the bars; log axis so the long, rare flows stay visible.")

        # -- the same counts if the data had been binned at other bin sizes
        if self.fine_by:
            bins_ = sorted(self.fine_by)
            cols_ = [f"{b:g}-min bins" for b in bins_]
            fb = pd.DataFrame({c: self.fine_by[b] for c, b in zip(cols_, bins_)},
                              index=pd.Index(labs, name="duration")).astype(np.int64)
            fb = fb[(fb.sum(axis=1) > 0).to_numpy() | (np.arange(len(labs)) >= keep[0])]
            R.table(fb.reset_index(), f"{tag}_flows_per_duration_by_bin",
                    f"Number of flows per duration interval at other bin sizes, computed exactly from this file's "
                    f"{bmin:g}-minute bins (a flow's duration at bin size B = number of B-minute bins it touches x B, "
                    f"so the same flow gets longer with coarser bins). Total = {self.n_flows:,} flows in every column.",
                    max_rows=40)
            lb = pd.DataFrame({c: self.lg_by[b] for c, b in zip(cols_, bins_)},
                              index=pd.Index(LG_LABELS, name="length group")).astype(np.int64)
            R.table(lb.reset_index(), f"{tag}_length_groups_by_bin", "Flows per length group at each bin size.")
            el2 = pd.DataFrame({c: [self.elig_by[b][k] for k in ("2", "12", "60")] for c, b in zip(cols_, bins_)},
                               index=pd.Index(["span >= 2 bins", "span >= 12 bins", "span >= 60 bins"], name="filter"))
            R.table(el2.reset_index(), f"{tag}_min_bins_by_bin", "Flows passing --min-bins N at each bin size.")
            pal = [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
            fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
            x = np.arange(len(fb))
            for i, (c, b) in enumerate(zip(cols_, bins_)):
                v = fb[c].to_numpy().astype(float)
                axs[0].plot(x, np.where(v > 0, v, np.nan), marker="o", ms=5, lw=2, color=pal[i % 8], label=c)
            axs[0].set_yscale("log")
            axs[0].set_xticks(x, list(fb.index), rotation=40, ha="right", fontsize=7.5)
            axs[0].legend(fontsize=7.5, frameon=False)
            style(axs[0], "Flows per duration interval, by bin size", None, "flows (log)")
            w = 0.8 / len(bins_)
            for i, (c, b) in enumerate(zip(cols_, bins_)):
                axs[1].bar(np.arange(5) - 0.4 + w * (i + 0.5), lb[c].to_numpy(), w, color=pal[i % 8], label=c)
            axs[1].set_yscale("log")
            axs[1].set_xticks(range(5), LG_LABELS, rotation=30, ha="right", fontsize=7.5)
            style(axs[1], "Flows per length group, by bin size", None, "flows (log)")
            fig.tight_layout()
            R.fig(fig, f"{tag}_flows_per_duration_by_bin", "Exact values in the two tables above.")
            R.summary[tag]["flows_per_length_group_by_bin"] = {c: lb[c].astype(int).tolist() for c in cols_}
        R.summary[tag]["flows_per_length_group"] = dict(zip(LG_LABELS, lgt["flows"].astype(int).tolist()))
        R.summary[tag]["flows_per_duration"] = {k: int(v) for k, v in ft["flows"].items()}
        fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
        self.fh["pk"].plot(axs[0])
        style(axs[0], "Packets per flow", "packets", "flows")
        self.fh["by"].plot(axs[1], color=AQUA)
        style(axs[1], "Bytes per flow", "bytes")
        axs[2].bar((np.arange(50) + 0.5) / 50, self.fill, width=1 / 50, color=BLUE)
        style(axs[2], "Active bins / span (1 = traffic in every bin)", "share of the span with traffic")
        for ax in axs[:2]:
            ax.set_yscale("log")
        fig.tight_layout()
        R.fig(fig, f"{tag}_flow_sizes", "A low active share means the flow is mostly silent bins (zeros after padding).")

        # -- routers
        pr = self.acc.get("router", "sum")
        if pr is not None:
            pr_first = self.acc.get("router", "min")["first"]
            pr_last = self.acc.get("router", "max")["last"]
            pr["first"], pr["last"] = pr_first, pr_last
            pr = pr.sort_values("flows", ascending=False)
            out = pd.DataFrame({"router": [rname(c) for c in pr.index], "flows": pr["flows"].astype(int),
                                "rows": pr["rows"].astype(int), "packets": pr["packets"],
                                "bytes": pr["bytes"], "flows >= 10 min": pr["f10"].astype(int),
                                "flows >= 1 h": pr["f60"].astype(int),
                                "443 share %": 100 * pr["f443"] / pr["flows"], "OUIs": pr["ouis"].astype(int),
                                "median-free mean duration (min)": pr["dur"] / pr["flows"],
                                "first (UTC)": pd.to_datetime(pr["first"], unit="s"),
                                "last (UTC)": pd.to_datetime(pr["last"], unit="s")})
            out = out.rename(columns={"median-free mean duration (min)": "mean duration (min)"})
            if gs is not None:
                g2 = gs.reindex(pr.index)
                out["coverage %"] = g2["coverage %"].to_numpy()
                out["longest silence (h)"] = g2["longest_gap_h"].to_numpy()
                out[f"silences >= {a.gap_hours:g} h"] = g2["gaps_ge_6h"].to_numpy()
            R.table(out, f"{tag}_per_router", "Per router, most flows first.", max_rows=25)
            f = np.sort(pr["flows"].to_numpy())[::-1]
            fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
            axs[0].plot(np.arange(1, len(f) + 1), f, color=BLUE, lw=2)
            axs[0].set_yscale("log")
            style(axs[0], "Flows per router, sorted", "router rank", "flows")
            cs = np.cumsum(f) / f.sum()
            axs[1].plot(np.arange(1, len(f) + 1) / len(f) * 100, cs * 100, color=BLUE, lw=2)
            axs[1].plot([0, 100], [0, 100], color=GREY, lw=1, ls="--")
            top = max(1, int(round(0.1 * len(f))))
            axs[1].annotate(f"top 10% of routers = {cs[top - 1] * 100:.0f}% of flows", (10, cs[top - 1] * 100),
                            xytext=(30, 30), fontsize=8, color=TEXT2, arrowprops={"arrowstyle": "-", "color": GREY})
            style(axs[1], "Concentration of flows over routers", "% of routers (most flows first)", "% of flows")
            fig.tight_layout()
            R.fig(fig, f"{tag}_routers")
            R.summary[tag]["top10pct_routers_flow_share"] = float(cs[top - 1])

        # -- protocols and ports
        pt = self.acc.get("proto")
        if pt is not None:
            pt = pt.sort_values("flows", ascending=False)
            pt.index = [pname(c) for c in pt.index]
            for c in ("flows", "packets", "bytes"):
                pt[f"% {c}"] = 100 * pt[c] / max(1, pt[c].sum())
            pt.index.name = "protocol"
            R.table(pt.reset_index(), f"{tag}_protocols", "Protocol mix.")
        dpt = self.acc.get("dport")
        spt = self.acc.get("sport")
        if dpt is not None:
            dpt = dpt.sort_values("flows", ascending=False)
            dpt["% flows"] = 100 * dpt["flows"] / max(1, dpt["flows"].sum())
            dpt["% packets"] = 100 * dpt["packets"] / max(1, dpt["packets"].sum())
            dpt.index.name = "dst_port"
            R.table(dpt.reset_index().head(200), f"{tag}_dst_ports", "Destination ports, most flows first.", max_rows=20)
            top = dpt.head(20)
            fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
            labels = [str(int(p)) for p in top.index][::-1]
            axs[0].barh(labels, top["% flows"].to_numpy()[::-1], height=0.65,
                        color=[ORANGE if int(p) == 443 else BLUE for p in top.index][::-1])
            style(axs[0], "Top 20 destination ports (% of flows; 443 in orange)", "% of flows", grid="x")
            axs[0].tick_params(axis="y", labelsize=7.5)
            s443 = lgt["443 share %"].fillna(0).to_numpy()
            axs[1].bar(range(5), s443, color=ORANGE, width=0.6)
            for i, v in enumerate(s443):
                axs[1].text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=8, color=TEXT2)
            axs[1].set_xticks(range(5), LG_LABELS, rotation=20, fontsize=7.5)
            axs[1].set_ylim(0, 105)
            style(axs[1], "Flows on port 443 (src or dst) by length group", None, "% of flows")
            fig.tight_layout()
            R.fig(fig, f"{tag}_ports", "Port 443 = HTTPS (TCP) and QUIC (UDP); --exclude-ports 443 drops these flows.")
            n443 = float(self.lg[:, 3].sum())
            R.summary[tag]["share_443_flows"] = n443 / max(1, self.n_flows)
        if spt is not None:
            R.summary[tag]["distinct_src_ports"] = int(len(spt))
        self.report_no_web(R, V, tag, lgt, ft, labs, keep, pname, oname, pr)
        misc = []
        for nm, inv in (("cdir", inv_c), ("iot", None), ("ech", None)):
            s = self.acc.get(nm)
            if s is None:
                continue
            for k, v in s.items():
                lab = inv.get(k, "(none)") if inv is not None else str(k)
                misc.append({"field": {"cdir": "conn_direction", "iot": "is_iot", "ech": "has_ech"}[nm],
                             "value": lab, "flows": int(v), "% flows": 100.0 * v / max(1, self.n_flows)})
        R.table(pd.DataFrame(misc), f"{tag}_flags", "Connection direction, IoT flag and ECH flag (per flow).")

        # -- device makers (OUI)
        po = self.acc.get("oui")
        if po is not None:
            orr = self.acc.get("oui_router")
            n_r = orr.groupby(level=0).size()
            po["routers"] = n_r.reindex(po.index).fillna(0).astype(int)
            po = po.sort_values("flows", ascending=False)
            names_ = [oname(c) for c in po.index]
            out = pd.DataFrame({"oui": names_, "vendor": [V(o) for o in names_], "routers": po["routers"].to_numpy(),
                                "flows": po["flows"].astype(int).to_numpy(), "packets": po["packets"].to_numpy(),
                                "bytes": po["bytes"].to_numpy(),
                                "% flows": 100 * po["flows"].to_numpy() / max(1, po["flows"].sum()),
                                "flows >= 10 min": po["f10"].astype(int).to_numpy(),
                                "443 share %": 100 * po["f443"].to_numpy() / po["flows"].to_numpy(),
                                "mean duration (min)": po["dur"].to_numpy() / po["flows"].to_numpy()})
            R.table(out, f"{tag}_per_oui", "Per device maker (OUI), most flows first. 'randomized MAC' = locally "
                    "administered address: not a stable device type.", max_rows=25)
            ven = out.groupby("vendor")[["flows", "packets"]].sum().sort_values("flows", ascending=False)
            rnd = float(ven.loc["randomized MAC", "flows"]) / max(1, ven["flows"].sum()) if "randomized MAC" in ven.index else 0
            R.summary[tag]["randomized_mac_flow_share"] = rnd
            top = out.head(20)
            fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
            lab = [f"{o} · {v}" for o, v in zip(top["oui"], top["vendor"])][::-1]
            axs[0].barh(lab, top["flows"].to_numpy()[::-1], color=BLUE, height=0.65)
            axs[0].set_xscale("log")
            style(axs[0], "Top 20 OUIs by flows", "flows (log)", grid="x")
            axs[0].tick_params(axis="y", labelsize=7)
            axs[1].barh(lab, top["routers"].to_numpy()[::-1], color=AQUA, height=0.65)
            style(axs[1], "... on how many routers", "routers", grid="x")
            axs[1].set_yticklabels([])
            fig.tight_layout()
            R.fig(fig, f"{tag}_ouis", f"Randomized MACs: {100 * rnd:.1f}% of the flows.")
            # per-OUI comparisons from the flow sample
            S = self.flow_sample
            if S is not None and len(S):
                S = S.copy()
                S["oui"] = [oname(c) for c in S["o"]]
                tops = [o for o in out["oui"].head(14) if o in set(S["oui"])][:12]
                S = S[S["oui"].isin(tops)]
                if len(S):
                    S["fwd size"] = S["fb"] / S["fp"].where(S["fp"] > 0)
                    S["bwd size"] = S["bb"] / S["bp"].where(S["bp"] > 0)
                    S["pk/min"] = S["pk"] / S["dur"]
                    mets = [("dur", "duration (min)", True), ("pk", "packets per flow", True),
                            ("pk/min", "packets per minute", True), ("fwd size", "mean fwd packet size (B)", False),
                            ("bwd size", "mean bwd packet size (B)", False)]
                    fig, axs = plt.subplots(len(mets), 1, figsize=(12, 2.5 * len(mets)), sharex=True)
                    lab = [f"{o}\n{V(o)}" for o in tops]
                    for ax, (c, t_, lg_) in zip(axs, mets):
                        data = [S.loc[S["oui"] == o, c].dropna().to_numpy() for o in tops]
                        data = [d[d > 0] if lg_ else d for d in data]
                        data = [d if len(d) else np.array([np.nan]) for d in data]
                        ax.boxplot(data, showfliers=False, widths=0.55, patch_artist=True,
                                   boxprops={"facecolor": "#cfe2f9", "edgecolor": BLUE},
                                   medianprops={"color": ORANGE, "linewidth": 2},
                                   whiskerprops={"color": GREY}, capprops={"color": GREY})
                        if lg_:
                            ax.set_yscale("log")
                        style(ax, t_)
                    axs[-1].set_xticks(range(1, len(tops) + 1), lab, fontsize=7, rotation=0)
                    fig.tight_layout()
                    R.fig(fig, f"{tag}_oui_compare", f"Per-OUI comparison on a uniform random sample of "
                          f"{len(self.flow_sample):,} flows (boxes = quartiles, whiskers = 1.5 IQR, no outliers).")
                    sh = S.groupby("oui")["lg"].value_counts(normalize=True).unstack(fill_value=0).reindex(tops)
                    sh = sh.reindex(columns=range(5), fill_value=0) * 100
                    fig, ax = plt.subplots(figsize=(12, 3.6))
                    bottom = np.zeros(len(tops))
                    seq = ["#cfe2f9", "#8fbcef", "#4f95e2", "#257de0", "#0f4f99"]
                    for g_ in range(5):
                        ax.bar(range(len(tops)), sh[g_].to_numpy(), bottom=bottom, color=seq[g_], width=0.65,
                               label=LG_LABELS[g_], edgecolor="white", linewidth=1)
                        bottom += sh[g_].to_numpy()
                    ax.set_xticks(range(len(tops)), lab, fontsize=7)
                    ax.legend(fontsize=7.5, frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.13))
                    style(ax, None, None, "% of the OUI's flows")
                    fig.tight_layout()
                    R.fig(fig, f"{tag}_oui_length_groups", "Length-group mix per OUI (flow sample).")

        # -- packets vs duration (flow sample)
        S = self.flow_sample
        if S is not None and len(S) > 50:
            fig, ax = plt.subplots(figsize=(7.5, 5))
            hb = ax.hexbin(S["dur"], S["pk"].clip(lower=1), gridsize=60, xscale="log", yscale="log",
                           bins="log", cmap="Blues", mincnt=1)
            fig.colorbar(hb, ax=ax, label="flows (log)")
            style(ax, "Packets vs duration (flow sample)", "duration (min)", "packets", grid=None)
            R.fig(fig, f"{tag}_pk_vs_dur")
        return self


# --------------------------------------------------------------------------- #
# OUI series / windows                                                         #
# --------------------------------------------------------------------------- #
def profile_series(path, R, V, a):
    pf = pq.ParquetFile(path)
    cols = [c for c in ("router", "oui", "direction", "n_bins", "n_active_bins", "start", "end")
            if c in pf.schema_arrow.names]
    parts = [b.to_pandas() for b in pf.iter_batches(batch_size=500_000, columns=cols)]
    d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    R.section("Device-maker series (oui_series)")
    R.text(f"File <b>{html.escape(os.path.basename(path))}</b>: {fmt_bytes(os.path.getsize(path))}, "
           f"{len(d):,} series (router x OUI x direction).")
    if not len(d):
        return
    d["active %"] = 100.0 * d["n_active_bins"] / d["n_bins"].where(d["n_bins"] > 0)
    R.kpis([("series", fmt_int(len(d))), ("routers", fmt_int(d["router"].nunique())),
            ("OUIs", fmt_int(d["oui"].nunique())), ("median length (bins)", fmt_int(d["n_bins"].median())),
            ("median active share", f"{d['active %'].median():.1f}%")])
    R.summary["oui_series"] = {"series": len(d), "routers": int(d["router"].nunique()), "ouis": int(d["oui"].nunique())}
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    axs[0].hist(np.log10(d["n_bins"].clip(lower=1)), bins=50, color=BLUE)
    style(axs[0], "Series length", "bins (log10)", "series")
    axs[1].hist(d["active %"].dropna(), bins=50, range=(0, 100), color=AQUA)
    style(axs[1], "Share of bins with traffic", "% active bins")
    if "start" in d.columns:
        s = pd.to_datetime(d["start"]).dt.floor("D").value_counts().sort_index()
        axs[2].bar(s.index, s.to_numpy(), color=BLUE, width=0.9)
        axs[2].tick_params(axis="x", rotation=30)
        style(axs[2], "Series start day", None, "series")
    fig.tight_layout()
    R.fig(fig, "series_lengths", "Short or mostly silent series give windows that are mostly zeros.")
    g = d.groupby("oui").agg(routers=("router", "nunique"), series=("router", "size"),
                             median_bins=("n_bins", "median"), median_active=("active %", "median"))
    g = g.sort_values("routers", ascending=False)
    g.insert(0, "vendor", [V(o) for o in g.index])
    g.index.name = "oui"
    R.table(g.reset_index(), "series_per_oui", "Per OUI: on how many routers it is seen (the device-maker method "
            "compares an OUI across routers).", max_rows=25)
    if "direction" in d.columns:
        R.table(d.groupby("direction").agg(series=("router", "size"), median_bins=("n_bins", "median"),
                                           median_active_pct=("active %", "median")).reset_index(),
                "series_per_direction", "Per direction.")


def profile_windows(path, R, V, a):
    pf = pq.ParquetFile(path)
    cols = [c for c in ("oui", "direction", "n_active_bins", "router") if c in pf.schema_arrow.names]
    acc = Acc()
    n = 0
    W = None
    try:
        W = len(next(pf.iter_batches(batch_size=1, columns=["packet_count"])).column(0)[0].as_py())
    except Exception:
        pass
    for b in pf.iter_batches(batch_size=1_000_000, columns=cols):
        d = b.to_pandas()
        n += len(d)
        acc.add("act", d["n_active_bins"].value_counts())
        acc.add("oui", d.groupby("oui").agg(windows=("n_active_bins", "size"), active=("n_active_bins", "sum"),
                                            empty=("n_active_bins", lambda s: int((s == 0).sum()))))
    R.section("Device-maker windows (oui_windows)")
    R.text(f"File <b>{html.escape(os.path.basename(path))}</b>: {fmt_bytes(os.path.getsize(path))}, {n:,} windows"
           + (f" of {W} bins" if W else "") + ".")
    if not n:
        return
    act = acc.get("act").sort_index()
    empty = int(act.get(0, 0))
    R.kpis([("windows", fmt_int(n)), ("empty windows (0 active bins)", f"{100 * empty / n:.1f}%"),
            ("median active bins", fmt_int(np.repeat(act.index.to_numpy(), act.to_numpy().astype(int))[n // 2]))])
    R.summary["oui_windows"] = {"windows": n, "window_bins": W, "empty_share": empty / n}
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.bar(act.index, act.to_numpy(), color=BLUE, width=0.85)
    style(ax, "Active bins per window", "bins with traffic in the window", "windows")
    R.fig(fig, "windows_active", "series_to_windows --min-active N would drop the windows left of N.")
    o = acc.get("oui").sort_values("windows", ascending=False)
    o["empty %"] = 100 * o["empty"] / o["windows"]
    o["mean active bins"] = o["active"] / o["windows"]
    o.insert(0, "vendor", [V(x) for x in o.index])
    o.index.name = "oui"
    R.table(o.drop(columns=["active"]).reset_index(), "windows_per_oui", "Windows per OUI.", max_rows=20)


# --------------------------------------------------------------------------- #
# Packet store                                                                 #
# --------------------------------------------------------------------------- #
def _parts(d, kind):
    def key(p):
        m = re.search(r"-(\d+)\.parquet$", p)
        return int(m.group(1)) if m else 0
    return sorted(glob.glob(os.path.join(d, f"{kind}-*.parquet")), key=key)


def profile_packets(store, R, a):
    rdirs = sorted(d for d in glob.glob(os.path.join(store, "*")) if os.path.isdir(d))
    R.section("Packet store")
    if not rdirs:
        R.text("No router folder in the packet store.")
        return
    log(f"packet store: {len(rdirs):,} routers")
    rows, files, ivals = [], [], []
    for i, rd in enumerate(rdirs, 1):
        name = os.path.basename(rd)
        try:
            with open(os.path.join(rd, "state.json")) as fh:
                st = json.load(fh)
        except (OSError, ValueError):
            st = {}
        pk_parts = _parts(rd, "packets")
        n_rows, tmin, tmax, disk = 0, None, None, 0
        for p in pk_parts + _parts(rd, "conns") + _parts(rd, "ech"):
            disk += os.path.getsize(p)
        for p in pk_parts:
            try:
                md = pq.ParquetFile(p).metadata
            except Exception:
                continue
            n_rows += md.num_rows
            ci = md.schema.to_arrow_schema().get_field_index("ts_ms")
            for g in range(md.num_row_groups):
                s = md.row_group(g).column(ci).statistics
                if s is not None and s.has_min_max:
                    tmin = s.min if tmin is None else min(tmin, s.min)
                    tmax = s.max if tmax is None else max(tmax, s.max)
        fl = st.get("files", [])
        ts = np.array(sorted(int(m.group(1)) for f in fl for m in [re.search(r"(\d+)", f.get("name", ""))] if m),
                      np.int64)
        gaps_h = np.diff(ts) / 3.6e6 if len(ts) > 1 else np.array([])
        ivals.append(gaps_h)
        for f in fl:
            m = re.search(r"(\d+)", f.get("name", ""))
            if m:
                files.append((name[:12], int(m.group(1)), int(f.get("packets", 0)), int(f.get("size", 0))))
        rows.append({"router": name[:12], "log files": len(fl), "packets (state)": int(st.get("n_packets", 0)),
                     "packets (parquet)": n_rows, "connections": int(st.get("n_conns", 0)),
                     "open connections": len(st.get("open", {})), "disk": disk,
                     "first packet (UTC)": pd.to_datetime(tmin, unit="ms") if tmin is not None else pd.NaT,
                     "last packet (UTC)": pd.to_datetime(tmax, unit="ms") if tmax is not None else pd.NaT,
                     "median file interval (h)": float(np.median(gaps_h)) if len(gaps_h) else np.nan,
                     "longest file gap (h)": float(gaps_h.max()) if len(gaps_h) else np.nan,
                     f"file gaps >= {a.gap_hours:g} h": int((gaps_h >= a.gap_hours).sum())})
        if i % 200 == 0:
            log(f"  {i:,} / {len(rdirs):,} routers")
    t = pd.DataFrame(rows)
    t["packets / connection"] = t["packets (state)"] / t["connections"].where(t["connections"] > 0)
    bad = t[t["packets (state)"] != t["packets (parquet)"]]
    tot_pk, tot_c = int(t["packets (state)"].sum()), int(t["connections"].sum())
    R.kpis([("routers", fmt_int(len(t))), ("packets", fmt_int(tot_pk)), ("connections", fmt_int(tot_c)),
            ("log files converted", fmt_int(t["log files"].sum())), ("disk", fmt_bytes(float(t["disk"].sum()))),
            ("routers state != parquet", fmt_int(len(bad))),
            ("first packet (UTC)", str(t["first packet (UTC)"].min())[:16]),
            ("last packet (UTC)", str(t["last packet (UTC)"].max())[:16])])
    R.summary["packets"] = {"routers": len(t), "packets": tot_pk, "connections": tot_c,
                            "log_files": int(t["log files"].sum()), "disk_bytes": int(t["disk"].sum()),
                            "state_parquet_mismatch": len(bad)}
    if len(bad):
        R.note(f"{len(bad)} router(s) have a different packet count in state.json than in their parquet files "
               f"(a conversion was interrupted or files were changed by hand): see the table packets_per_router.csv.")
    t = t.sort_values("packets (state)", ascending=False)
    R.table(t, "packets_per_router", "Per router, most packets first.", max_rows=20)

    fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))
    p = t["packets (state)"].to_numpy()
    axs[0].plot(np.arange(1, len(p) + 1), np.maximum(p, 1), color=BLUE, lw=2)
    axs[0].set_yscale("log")
    style(axs[0], "Packets per router, sorted", "router rank", "packets")
    axs[1].hist(np.log10(t["connections"].clip(lower=1)), bins=40, color=AQUA)
    style(axs[1], "Connections per router", "connections (log10)", "routers")
    axs[2].hist(np.log10(t["packets / connection"].dropna().clip(lower=0.1)), bins=40, color=ORANGE)
    style(axs[2], "Mean packets per connection", "packets (log10)", "routers")
    fig.tight_layout()
    R.fig(fig, "packets_routers")

    if files:
        F = pd.DataFrame(files, columns=["router", "ms", "packets", "size"])
        F["day"] = pd.to_datetime(F["ms"], unit="ms").dt.floor("D")
        day = F.groupby("day").agg(files=("ms", "size"), routers=("router", "nunique"), packets=("packets", "sum"))
        fig, axs = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
        axs[0].bar(day.index, day["files"], color=BLUE, width=0.9)
        style(axs[0], "Log files per day (by the file's timestamp)")
        axs[1].bar(day.index, day["routers"], color=AQUA, width=0.9)
        style(axs[1], "Routers that sent a log file that day")
        axs[2].bar(day.index, day["packets"], color=BLUE, width=0.9)
        style(axs[2], "Packets in those files", "day (UTC)")
        fig.tight_layout()
        R.fig(fig, "packets_files_per_day", "Drops in files or routers per day = collection gaps.")
        iv = np.concatenate([x for x in ivals if len(x)]) if any(len(x) for x in ivals) else np.array([])
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.5))
        if len(iv):
            axs[0].hist(np.log10(np.clip(iv, 1e-3, None)), bins=60, color=BLUE)
            tk = [1 / 60, 0.25, 1, 6, 24, 24 * 7]
            axs[0].set_xticks(np.log10(tk), ["1 min", "15 min", "1 h", "6 h", "1 d", "1 w"])
            axs[0].set_yscale("log")
        style(axs[0], "Time between consecutive log files of a router", None, "intervals (log)")
        axs[1].hist(np.log10(F["packets"].clip(lower=1)), bins=50, color=AQUA)
        style(axs[1], "Packets per log file", "packets (log10)", "files")
        fig.tight_layout()
        R.fig(fig, "packets_file_intervals", f"Intervals well above the usual upload period are collection gaps; "
              f"the per-router table counts the gaps >= {a.gap_hours:g} h.")

    # packet sample
    rng = np.random.default_rng(0)
    pick = rng.choice(len(rdirs), min(a.packet_routers, len(rdirs)), replace=False) if a.packet_routers > 0 else []
    size_h = {0: np.zeros(64, np.int64), 1: np.zeros(64, np.int64)}
    gap_h = LogHist()
    n_s = {0: 0, 1: 0}
    for j in pick:
        parts = _parts(rdirs[j], "packets")
        got = 0
        for p in parts:
            for b in pq.ParquetFile(p).iter_batches(batch_size=500_000, columns=["uid", "ts_ms", "size", "dir"]):
                d = b.to_pandas()
                for dv in (0, 1):
                    s = d.loc[d["dir"] == dv, "size"].to_numpy()
                    n_s[dv] += len(s)
                    size_h[dv] += np.bincount(np.minimum(s // 25, 63).astype(np.int64), minlength=64)
                d = d.sort_values("uid", kind="stable")
                u, t_ = d["uid"].to_numpy(), d["ts_ms"].to_numpy()
                same = u[1:] == u[:-1]
                gap_h.add((t_[1:] - t_[:-1])[same] / 1000.0)
                got += len(d)
                if got >= a.packet_sample:
                    break
            if got >= a.packet_sample:
                break
    if n_s[0] + n_s[1]:
        R.text(f"<b>Packet sample</b>: up to {a.packet_sample:,} packets from each of {len(pick)} random routers "
               f"({n_s[0] + n_s[1]:,} packets; out = sent by the device = fwd).")
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
        x = np.arange(64) * 25
        axs[0].bar(x, size_h[1] / max(1, n_s[1]) * 100, width=11, align="edge", color=BLUE, label="out (fwd)")
        axs[0].bar(x + 12, size_h[0] / max(1, n_s[0]) * 100, width=11, align="edge", color=ORANGE, label="in (bwd)")
        axs[0].legend(fontsize=8, frameon=False)
        style(axs[0], f"Packet size (last bar = >= 1575 B); out {100 * n_s[1] / (n_s[0] + n_s[1]):.0f}% of packets",
              "bytes", "% of packets of that direction")
        gap_h.plot(axs[1], color=AQUA)
        axs[1].set_yscale("log")
        style(axs[1], "Time between consecutive packets of a connection", "seconds", "packets (log)")
        fig.tight_layout()
        R.fig(fig, "packets_sample", "Sizes of 0 B are packets without payload (pure ACKs) if the logger records "
              "payload size.")
        R.summary["packets"]["sample_out_share"] = n_s[1] / (n_s[0] + n_s[1])


def profile_pipeline_log(path, R):
    R.section("Orphan packets and bad lines (pipeline log)")
    orph = bad = runs = 0
    pat1 = re.compile(r"\(orphan packets ([\d,]+), bad lines ([\d,]+)\)")
    pat2 = re.compile(r"orphan_pkts=([\d,]+) bad_lines=([\d,]+)")
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = pat1.search(line) or pat2.search(line)
            if m:
                runs += 1
                orph += int(m.group(1).replace(",", ""))
                bad += int(m.group(2).replace(",", ""))
    if not runs:
        R.text("No line with orphan packet / bad line totals was found in the log.")
        return
    R.kpis([("conversion runs found", fmt_int(runs)), ("orphan packets", fmt_int(orph)), ("bad lines", fmt_int(bad))])
    R.text("Orphan packet = a pkt line whose connection was never opened (its new_conn line is in a log file that "
           "is missing or was converted out of order). Bad line = a line that could not be parsed (cut or glued). "
           "Totals are summed over every conversion summary line in the log.")
    R.summary["pipeline_log"] = {"runs": runs, "orphan_packets": orph, "bad_lines": bad}


# --------------------------------------------------------------------------- #
def find(names, dirs):
    for n in names:
        for d in dirs:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "parquet"),
                    help="folder with the data parquets (default $ANOMALY_ROOT/data/parquet)")
    ap.add_argument("--packets-dir", default=None,
                    help="packet store folder (default: data/packets or data/parquet/packets under the project)")
    ap.add_argument("--out", default=None, help="output folder (default $ANOMALY_ROOT/results/profile/<date_time>)")
    ap.add_argument("--skip", default="", help="comma-separated parts to leave out: flows5,flows60,series,windows,packets")
    ap.add_argument("--max-rows", type=int, default=0, help="read only the first N rows of each flow file (0 = all)")
    ap.add_argument("--batch-rows", type=int, default=2_000_000, help="rows per read batch (memory vs speed)")
    ap.add_argument("--sample-rows", type=int, default=2_000_000, help="random rows kept for the correlation plot")
    ap.add_argument("--sample-flows", type=int, default=1_000_000, help="random flows kept for the per-OUI plots")
    ap.add_argument("--bin-sizes", default="1,2,5,10,15,30,60",
                    help="bin sizes in minutes for the 'flows per duration interval by bin size' tables; only "
                         "multiples of a file's own bin are used (60s file: all, 5-min file: 5,10,15,30,60)")
    ap.add_argument("--web-ports", default="80,443",
                    help="ports whose flows count as HTTP / QUIC (src or dst port) for the 'without HTTP / QUIC' "
                         "tables; 80 = HTTP, 443 = HTTPS (TCP) and QUIC (UDP)")
    ap.add_argument("--gap-hours", type=float, default=6.0, help="a silence / file gap at least this long is counted")
    ap.add_argument("--packet-routers", type=int, default=40, help="routers sampled for packet sizes and gaps (0 = none)")
    ap.add_argument("--packet-sample", type=int, default=1_000_000, help="packets read per sampled router")
    ap.add_argument("--pipeline-log", default=None, help="pipeline log to read orphan packets / bad lines from")
    ap.add_argument("--vendor-csv", default=os.environ.get("OUI_VENDOR_CSV") or os.path.join(ROOT, "data", "oui_vendors.csv"))
    a = ap.parse_args()
    skip = {s.strip() for s in a.skip.split(",") if s.strip()}
    try:
        a.bin_sizes = sorted({float(x) for x in a.bin_sizes.split(",") if x.strip()})
    except ValueError:
        ap.error("--bin-sizes: give minutes, e.g. 1,5,15,60")
    try:
        a.web_ports = sorted({int(x) for x in a.web_ports.split(",") if x.strip()})
    except ValueError:
        ap.error("--web-ports: give port numbers, e.g. 80,443")
    unknown = skip - {"flows5", "flows60", "series", "windows", "packets"}
    if unknown:
        ap.error(f"unknown --skip part(s): {', '.join(sorted(unknown))}")
    out = a.out or os.path.join(ROOT, "results", "profile", time.strftime("%Y-%m-%d_%H%M"))
    R = Report(out)
    V = Vendors(a.vendor_csv)
    data = a.data_dir
    dirs = [data, os.path.dirname(data.rstrip("/"))]
    t0 = time.time()
    log(f"writing the profile to {out}")

    inv = []
    for f in sorted(glob.glob(os.path.join(data, "*.parquet"))):
        try:
            md = pq.ParquetFile(f).metadata
            inv.append({"file": os.path.basename(f), "size": fmt_bytes(os.path.getsize(f)), "rows": md.num_rows,
                        "row groups": md.num_row_groups, "columns": md.num_columns,
                        "modified (UTC)": pd.to_datetime(os.path.getmtime(f), unit="s").floor("s")})
        except Exception as e:
            inv.append({"file": os.path.basename(f), "size": fmt_bytes(os.path.getsize(f)), "rows": None,
                        "row groups": None, "columns": None, "modified (UTC)": f"unreadable: {e}"})
    R.section("Data files")
    R.text(f"Profile made {time.strftime('%Y-%m-%d %H:%M')} (server time). Every file is read in batches; "
           f"nothing is loaded whole.")
    R.table(pd.DataFrame(inv), "inventory", "Parquet files in the data folder.")

    for tag, names, bin_name in (("flows5", ["new_data_aggregated_5min.parquet", "new_data_aggregated_300s.parquet"], "5-minute"),
                                 ("flows60", ["new_data_aggregated_60s.parquet", "new_data_aggregated_1min.parquet"], "1-minute")):
        if tag in skip:
            continue
        p = find(names, dirs)
        if not p:
            log(f"{tag}: no file ({names[0]}) -> skipped")
            continue
        log(f"{tag}: {os.path.basename(p)} ({pq.ParquetFile(p).metadata.num_rows:,} rows)")
        FlowProfile(p, a).run().report(R, V, tag, bin_name)
        plt.close("all")
    if "series" not in skip:
        p = find(["oui_series.parquet"], dirs)
        if p:
            log("series: oui_series.parquet")
            profile_series(p, R, V, a)
    if "windows" not in skip:
        p = find(["oui_windows.parquet"], dirs)
        if p:
            log("windows: oui_windows.parquet")
            profile_windows(p, R, V, a)
    if "packets" not in skip:
        root = os.path.dirname(data.rstrip("/"))
        store = a.packets_dir or next((d for d in (os.path.join(root, "packets"), os.path.join(data, "packets"),
                                                   os.path.join(ROOT, "data", "packets")) if os.path.isdir(d)), None)
        if store and os.path.isdir(store):
            profile_packets(store, R, a)
        else:
            log("packets: no packet store found (use --packets-dir) -> skipped")
    if a.pipeline_log:
        profile_pipeline_log(a.pipeline_log, R)
    R.write("Router traffic data profile",
            "What is in the data files of the anomaly detection project: volume, quality, coverage over time, "
            "routers, device makers, protocols and ports. Times are UTC.")
    log(f"done in {time.time() - t0:.0f}s: report.html, {len(os.listdir(R.png))} plots, tables/ in {out}")


if __name__ == "__main__":
    main()
