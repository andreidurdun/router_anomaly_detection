#!/usr/bin/env python3
"""
new_data_feature_extractor.py

Router flow logs -> per-(connection, 5-min bin) features parquet, in the format
anomaly_kl.py expects, PLUS per-connection metadata for the anomaly report.

Log lines (one router per folder, files read in upload order):
    new_conn,<conn_id>,<unix_ms>,<oui>,<is_iot>,<direction>,<proto>,<sport>,<dport>
    pkt,<conn_id>,<ms_since_prev_pkt>,<size>,<out|in>      out = sent by the client
    ech,<conn_id>                                          client hello SNI = mitm_force
Only new_conn has an absolute timestamp; a pkt time is ms since the previous packet of
the SAME connection, so files must be processed in order.

MEMORY SAFETY (the previous version OOM'd): the old code appended EVERY packet of a
router to one Python list and built one giant DataFrame. Here we aggregate on the fly
into per-(connection,bin,dir) accumulators (plain dicts of running sums), so memory is
O(active connections x bins), never O(packets). Each router is written to its own
parquet part immediately and freed; parts are concatenated (or kept) at the end.

Unit = connection (conn_id is made globally unique as "<router>_<local_id>_<start_ms>",
so an id reused after a restart never merges two connections).

Output columns:
  conn_id, datetime, packet_count, fwd_packet_count, bwd_packet_count,
  fwd_bytes, bwd_bytes, fwd_mean_packet_size, bwd_mean_packet_size,
  fwd_mean_iat, bwd_mean_iat,
  fwd_std_packet_size, bwd_std_packet_size   (population std of the packet sizes in the bin)
  fwd_max_iat, bwd_max_iat                   (longest gap between two packets in the bin, s)
  router (full folder name), oui, is_iot, protocol, src_port, dst_port,
  conn_direction, has_ech

USAGE
  python src/extractors/new_data_feature_extractor.py --input-dir /mnt/new-router-data
  python src/extractors/new_data_feature_extractor.py --input-dir DIR --out OUT.parquet --workers 8
  # keep per-router parts instead of one big file (lowest memory at the end):
  python src/extractors/new_data_feature_extractor.py --input-dir DIR --keep-parts
"""
import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_BIN_S = 300

OUT_COLS = ["conn_id", "datetime", "packet_count",
            "fwd_packet_count", "bwd_packet_count", "fwd_bytes", "bwd_bytes",
            "fwd_mean_packet_size", "bwd_mean_packet_size",
            "fwd_mean_iat", "bwd_mean_iat",
            "fwd_std_packet_size", "bwd_std_packet_size", "fwd_max_iat", "bwd_max_iat",
            "router", "oui", "is_iot", "protocol", "src_port", "dst_port",
            "conn_direction", "has_ech"]


def _log(m):
    print(f"[extract] {m}", flush=True)


def _log_files(router_dir):
    mp = os.path.join(router_dir, "manifest.json")
    if os.path.exists(mp):
        try:
            with open(mp) as fh:
                files = json.load(fh).get("files", [])
            if files:
                return [os.path.join(router_dir, f) for f in files]
        except Exception:
            pass
    return sorted(glob.glob(os.path.join(router_dir, "flows_*.log")))


def process_router(router_dir, router_id, out_path, router_name=None, bin_s=DEFAULT_BIN_S, exclude_ports=()):
    """Stream the router's logs, aggregate per (conn, bin, dir) on the fly, write one
    parquet part. Returns (n_conns, n_pkts, n_rows, orphan, bad).
    exclude_ports: connections with this source or destination port are left out (they keep their
    number, so the conn_id of every other connection stays the same)."""
    excl = set(exclude_ports or ())
    # per-connection metadata (small: one entry per connection)
    meta = {}                 # uid -> dict(start_ms, oui, is_iot, proto, sport, dport, direction, ech, last_ts_by_dir)
    local2uid = {}            # current local_id -> uid (reset semantics via start ts)
    # per (uid, bin, dir) running accumulators
    acc = {}                  # (uid, bin, d) -> [count, sum_bytes, sum_iat, n_iat, sum_sq_bytes, max_iat]
    orphan = bad = n_pkts = 0
    uid_seq = 0

    for fp in _log_files(router_dir):
        if not os.path.exists(fp):
            continue
        with open(fp, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                p = line.rstrip("\n").split(",")
                tag = p[0]
                try:
                    if tag == "new_conn":
                        # new_conn,id,unix_ms,oui,is_iot,direction,proto,sport,dport
                        lid = p[1]; start = int(p[2])
                        uid = uid_seq; uid_seq += 1
                        if excl and (_toint(p[7]) in excl or _toint(p[8]) in excl):
                            local2uid[lid] = -1          # left out: its packets are skipped
                            continue
                        local2uid[lid] = uid
                        meta[uid] = {
                            "start": start, "oui": p[3], "is_iot": p[4],
                            "direction": p[5], "proto": p[6].lower(),
                            "sport": _toint(p[7]), "dport": _toint(p[8]),
                            "ech": 0, "last": {}}
                    elif tag == "pkt":
                        # pkt,id,ms_since_prev,size,dir
                        uid = local2uid.get(p[1])
                        if uid is None:
                            orphan += 1
                            continue
                        if uid < 0:
                            continue
                        m = meta[uid]
                        rel = int(p[2]); size = int(p[3])
                        d = "fwd" if p[4].strip() == "out" else "bwd"
                        # absolute time of this packet (ms) = start + cumulative rel per dir?
                        # spec: rel is ms since the PREVIOUS packet of the same connection.
                        # maintain a per-connection running clock.
                        cur = m["last"].get("_clock", m["start"]) + rel
                        m["last"]["_clock"] = cur
                        ts_s = cur / 1000.0
                        b = int(ts_s // bin_s) * bin_s
                        key = (uid, b, d)
                        a = acc.get(key)
                        if a is None:
                            acc[key] = [1, float(size), 0.0, 0, float(size) * size, 0.0]   # first pkt: no iat
                        else:
                            a[0] += 1; a[1] += size; a[4] += float(size) * size
                        # intra-bin IAT per direction: gap since previous pkt of same dir in same bin
                        lk = ("lastpkt", d, b)
                        prev = m["last"].get(lk)
                        if prev is not None:
                            g = ts_s - prev
                            acc[key][2] += g; acc[key][3] += 1
                            if g > acc[key][5]:
                                acc[key][5] = g
                        m["last"][lk] = ts_s
                        n_pkts += 1
                    elif tag == "ech":
                        uid = local2uid.get(p[1])
                        if uid is not None and uid >= 0:
                            meta[uid]["ech"] = 1
                except (IndexError, ValueError):
                    bad += 1

    if not acc:
        return 0, 0, 0, orphan, bad

    # build wide rows per (uid, bin) from the accumulators
    tmp = {}                   # (uid, bin) -> dict of channel sums
    for (uid, b, d), (cnt, sb, siat, niat, sq, mx) in acc.items():
        row = tmp.setdefault((uid, b), {})
        row[f"{d}_packet_count"] = cnt
        row[f"{d}_bytes"] = sb
        row[f"{d}_mean_packet_size"] = sb / cnt if cnt else 0.0
        row[f"{d}_mean_iat"] = (siat / niat) if niat else 0.0
        row[f"{d}_std_packet_size"] = float(np.sqrt(max(sq / cnt - (sb / cnt) ** 2, 0.0))) if cnt else 0.0
        row[f"{d}_max_iat"] = mx
    acc.clear()

    uids = np.fromiter((u for (u, _b) in tmp), dtype=np.int64, count=len(tmp))
    bins = np.fromiter((b for (_u, b) in tmp), dtype=np.int64, count=len(tmp))
    def col(name, default=0.0):
        return np.fromiter((r.get(name, default) for r in tmp.values()), dtype=np.float64, count=len(tmp))
    fpc, bpc = col("fwd_packet_count"), col("bwd_packet_count")
    out = {
        "uid": uids, "bin": bins,
        "fwd_packet_count": fpc, "bwd_packet_count": bpc,
        "packet_count": fpc + bpc,
        "fwd_bytes": col("fwd_bytes"), "bwd_bytes": col("bwd_bytes"),
        "fwd_mean_packet_size": col("fwd_mean_packet_size"),
        "bwd_mean_packet_size": col("bwd_mean_packet_size"),
        "fwd_mean_iat": col("fwd_mean_iat"), "bwd_mean_iat": col("bwd_mean_iat"),
        "fwd_std_packet_size": col("fwd_std_packet_size"), "bwd_std_packet_size": col("bwd_std_packet_size"),
        "fwd_max_iat": col("fwd_max_iat"), "bwd_max_iat": col("bwd_max_iat"),
    }
    df = pd.DataFrame(out)
    tmp.clear()

    # attach metadata + globally-unique conn_id
    mdf = pd.DataFrame.from_dict(meta, orient="index")
    mdf.index.name = "uid"
    df = df.merge(mdf, left_on="uid", right_index=True, how="left")
    df["conn_id"] = (router_id + "_" + df["uid"].astype(str) + "_" + df["start"].astype("int64").astype(str))
    df["datetime"] = pd.to_datetime(df["bin"], unit="s")
    df["router"] = router_name or router_id
    df["is_iot"] = pd.to_numeric(df["is_iot"], errors="coerce").fillna(0).astype("int8")
    df = df.rename(columns={"proto": "protocol", "sport": "src_port", "dport": "dst_port",
                            "direction": "conn_direction", "ech": "has_ech"})
    for c in OUT_COLS:
        if c not in df.columns:
            df[c] = 0
    df = df[OUT_COLS]
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_path)
    return len(meta), n_pkts, len(df), orphan, bad


# process_store() splits a big router into chunks of connections (uid % n_chunks == k), each one read
# and aggregated on its own, so the memory per worker stays bounded (the rows of a connection never span chunks)
CHUNK_PACKETS = 8_000_000          # about 2-3 GB of memory per chunk in the worst case (one row per packet)
CHUNK_CONNS = 1_000_000


def _store_chunks(store_router, bin_s):
    import packet_store as PS
    st = PS.load_state(store_router)
    n = max(int(st.get("n_packets", 0)) / CHUNK_PACKETS, int(st.get("n_conns", 0)) / CHUNK_CONNS)
    n *= max(1.0, 300.0 / float(bin_s)) ** 0.5           # smaller bins -> more rows per connection
    return max(1, int(np.ceil(n)))


def _iter_file(path, batch_rows=4_000_000):
    for b in pq.ParquetFile(path).iter_batches(batch_size=batch_rows):
        yield b.to_pandas()


def _split_packets(store_router, n_chunks, tmp_dir):
    """One pass over the router's packets, written to n_chunks files by uid % n_chunks (log order kept)."""
    import packet_store as PS
    paths = [os.path.join(tmp_dir, f"chunk{k}.parquet") for k in range(n_chunks)]
    writers = [pq.ParquetWriter(p, PS.PKT_SCHEMA) for p in paths]
    try:
        for b in PS.iter_packets(store_router):
            key = b["uid"].to_numpy() % n_chunks
            for k in range(n_chunks):
                part = b[key == k]
                if len(part):
                    writers[k].write_table(pa.Table.from_pandas(part, schema=PS.PKT_SCHEMA, preserve_index=False))
    finally:
        for w in writers:
            w.close()
    return paths


def _store_aggregate(batches, binms):
    """(uid, bin, dir) aggregates of the packets of these batches. Returns (DataFrame or None, n_pkts)."""
    parts, carry, n_pkts = [], None, 0          # carry: last ts_ms per (uid, dir), key = uid*2 + dir
    for b in batches:
        if b.empty:
            continue
        n_pkts += len(b)
        b = b.reset_index(drop=True)
        b["k"] = b["uid"].to_numpy(np.int64) * 2 + b["dir"].to_numpy(np.int64)
        b = b.sort_values("k", kind="stable")           # stable: keeps the log (time) order per key
        kk = b["k"].to_numpy(); ts = b["ts_ms"].to_numpy(np.int64)
        prev = np.empty(len(b), np.int64); prev[1:] = ts[:-1]
        first = np.ones(len(b), bool); first[1:] = kk[1:] != kk[:-1]
        prev_ok = ~first
        if carry is not None and first.any():
            cp = carry.reindex(kk[first])
            prev[first] = cp.fillna(-1).to_numpy(np.int64)
            prev_ok[first] = cp.notna().to_numpy()
        bins = ts // binms
        gap_ok = prev_ok & ((prev // binms) == bins) & (prev >= 0)
        gap = np.where(gap_ok, (ts - np.where(gap_ok, prev, ts)) / 1000.0, np.nan)
        size = b["size"].to_numpy(np.float64)
        g = pd.DataFrame({"uid": b["uid"].to_numpy(), "bin": bins, "dir": b["dir"].to_numpy(),
                          "n": 1, "sb": size, "sq": size * size, "gap": gap})
        del b, size, gap, prev, first, prev_ok
        a = g.groupby(["uid", "bin", "dir"], sort=False).agg(
            n=("n", "sum"), sb=("sb", "sum"), sq=("sq", "sum"),
            siat=("gap", "sum"), niat=("gap", "count"), mx=("gap", "max"))
        del g
        parts.append(a)
        last = pd.Series(ts, index=kk).groupby(level=0).last()
        carry = last if carry is None else pd.concat([carry, last]).groupby(level=0).last()
    if not parts:
        return None, n_pkts
    a = pd.concat(parts)
    del parts
    if a.index.has_duplicates:                         # a (uid, bin, dir) can span two batches
        a = a.groupby(level=[0, 1, 2]).agg(n=("n", "sum"), sb=("sb", "sum"), sq=("sq", "sum"),
                                           siat=("siat", "sum"), niat=("niat", "sum"), mx=("mx", "max"))
    return a.reset_index(), n_pkts


def process_store(store_router, router_id, out_path, router_name=None, bin_s=DEFAULT_BIN_S, exclude_ports=()):
    """The same per-(connection, bin) features as process_router(), computed from the router's PACKET
    STORE (packet_store.py) instead of its logs. Streams the packets batch by batch (the gap to the
    previous packet of a connection+direction is carried across batches). A big router is first split
    on disk into chunks of connections (uid % n_chunks), done one at a time, so memory stays bounded.
    exclude_ports: connections with this source or destination port are left out.
    Returns (n_conns, n_pkts, n_rows, 0, 0)."""
    import shutil
    import tempfile
    import packet_store as PS                   # next to this file
    binms = int(bin_s) * 1000
    n_chunks = _store_chunks(store_router, bin_s)
    conn_parts = PS._parts(store_router, "conns")
    conns = pa.concat_tables([pq.read_table(p) for p in conn_parts]) if conn_parts else None
    ech = [pq.read_table(p).column("uid").to_numpy() for p in PS._parts(store_router, "ech")]
    ech_u = np.unique(np.concatenate(ech)) if ech else np.array([], np.int64)
    tmp_dir = tempfile.mkdtemp(prefix=".chunks_", dir=os.path.dirname(os.path.abspath(out_path))) if n_chunks > 1 else None
    writer, n_pkts, n_rows = None, 0, 0
    try:
        sources = (_split_packets(store_router, n_chunks, tmp_dir) if n_chunks > 1 else [None])
        for k, src in enumerate(sources):
            a, n = _store_aggregate(PS.iter_packets(store_router) if src is None else _iter_file(src), binms)
            if src is not None:
                os.remove(src)
            n_pkts += n
            if a is None:
                continue
            a["mean_size"] = a["sb"] / a["n"]
            a["std_size"] = np.sqrt(np.maximum(a["sq"] / a["n"] - a["mean_size"] ** 2, 0.0))
            a["mean_iat"] = np.where(a["niat"] > 0, a["siat"] / a["niat"].where(a["niat"] > 0, 1), 0.0)
            a["max_iat"] = a["mx"].fillna(0.0)
            wide = None
            for dv, d in ((1, "fwd"), (0, "bwd")):
                x = a[a["dir"] == dv].set_index(["uid", "bin"])[["n", "sb", "mean_size", "mean_iat", "std_size", "max_iat"]]
                x.columns = [f"{d}_packet_count", f"{d}_bytes", f"{d}_mean_packet_size", f"{d}_mean_iat",
                             f"{d}_std_packet_size", f"{d}_max_iat"]
                wide = x if wide is None else wide.join(x, how="outer")
            del a, x
            df = wide.fillna(0.0).astype("float64").reset_index()
            del wide
            df["packet_count"] = df["fwd_packet_count"] + df["bwd_packet_count"]
            if conns is not None:
                ct = conns if n_chunks == 1 else conns.filter(pa.array(conns.column("uid").to_numpy() % n_chunks == k))
                c = ct.to_pandas().rename(columns={"start_ms": "start"})
                c["has_ech"] = np.isin(c["uid"].to_numpy(), ech_u).astype("int64")
                df = df.merge(c, on="uid", how="left")
                del c, ct
            df["datetime"] = pd.to_datetime(df["bin"] * int(bin_s), unit="s")
            df["router"] = router_name or router_id
            df["is_iot"] = pd.to_numeric(df["is_iot"], errors="coerce").fillna(0).astype("int8") \
                if "is_iot" in df.columns else 0
            for col in OUT_COLS:
                if col not in df.columns:
                    df[col] = 0
            if exclude_ports:
                ex = list(exclude_ports)
                df = df[~(pd.to_numeric(df["src_port"], errors="coerce").isin(ex) |
                          pd.to_numeric(df["dst_port"], errors="coerce").isin(ex))]
            t = pa.Table.from_pandas(df[OUT_COLS], preserve_index=False)
            del df
            if writer is None:
                writer = pq.ParquetWriter(out_path, t.schema)
            elif t.schema != writer.schema:
                t = t.cast(writer.schema)
            writer.write_table(t)
            n_rows += len(t)
            del t
    finally:
        if writer is not None:
            writer.close()
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return (len(conns) if conns is not None else 0), n_pkts, n_rows, 0, 0


def _toint(x):
    try:
        return int(x)
    except ValueError:
        return -1


def _work(t):
    rdir, rid, out_path, bin_s = t
    try:
        return out_path, process_router(rdir, rid, out_path,
                                        router_name=os.path.basename(rdir.rstrip("/")), bin_s=bin_s)
    except Exception as e:
        return None, ("ERR", str(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out", default=None,
                    help="output parquet (default data/parquet/new_data_aggregated_<bin>s.parquet)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--bin-seconds", type=int, default=DEFAULT_BIN_S,
                    help="bin size in seconds (default 300 = 5 min; use 60 for 1-minute bins). "
                         "The analysis must then be told the same bin: anomaly_kl.py --bin 1min")
    ap.add_argument("--keep-parts", action="store_true",
                    help="keep one parquet per router instead of one combined file "
                         "(lowest peak memory; anomaly_kl can read a directory of parts)")
    ap.add_argument("--only-routers", default=None, help="comma-separated router folder names (test)")
    args = ap.parse_args()

    rdirs = sorted(d for d in glob.glob(os.path.join(args.input_dir, "*")) if os.path.isdir(d))
    if args.only_routers:
        keep = set(args.only_routers.split(","))
        rdirs = [d for d in rdirs if os.path.basename(d) in keep]
    if not rdirs:
        _log(f"no router folders in {args.input_dir}"); return

    out = args.out or f"/root/router_anomaly/data/parquet/new_data_aggregated_{args.bin_seconds}s.parquet"
    args.out = out
    parts_dir = args.out + ".parts"
    os.makedirs(parts_dir, exist_ok=True)
    jobs = [(d, os.path.basename(d.rstrip("/"))[:12],
             os.path.join(parts_dir, f"{i:06d}.parquet"), args.bin_seconds) for i, d in enumerate(rdirs)]
    _log(f"{len(jobs)} routers, workers={args.workers}, bin={args.bin_seconds}s")

    parts = []
    tot = np.zeros(5, dtype=np.int64)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_work, j): j[1] for j in jobs}
        for n, fu in enumerate(as_completed(futs), 1):
            out_path, res = fu.result()
            if out_path is None:
                _log(f"ERROR {futs[fu]}: {res[1]}")
            else:
                nc, npk, nr, orph, bad = res
                tot += np.array([nc, npk, nr, orph, bad])
                if nr > 0:
                    parts.append(out_path)
            if n % 20 == 0 or n == len(jobs):
                _log(f"{n}/{len(jobs)} routers; rows so far {tot[2]:,}")

    _log(f"connections={tot[0]:,} packets={tot[1]:,} rows={tot[2]:,} "
         f"orphan_pkts={tot[3]:,} bad_lines={tot[4]:,}")
    if not parts:
        _log("no data extracted"); return

    if args.keep_parts:
        _log(f"kept {len(parts)} parquet parts in {parts_dir}")
        _log(f"point anomaly_kl at the directory: --features-dir {parts_dir}")
        return

    # combine parts with a streaming ParquetWriter (never loads everything at once)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    writer = None
    for i, p in enumerate(sorted(parts), 1):
        t = pq.read_table(p)
        if writer is None:
            writer = pq.ParquetWriter(args.out, t.schema)
        writer.write_table(t)
        os.remove(p)
        if i % 50 == 0:
            _log(f"combined {i}/{len(parts)} parts")
    if writer is not None:
        writer.close()
    try:
        os.rmdir(parts_dir)
    except OSError:
        pass
    _log(f"wrote {args.out} ({tot[2]:,} rows)")


if __name__ == "__main__":
    main()
