#!/usr/bin/env python3
"""
packet_store.py  (src/extractors/)

The PACKET STORE: the router logs converted, losslessly, to packet-level parquet, so the logs can
be deleted and every data file (flow features at any bin, device-maker series, ...) can be rebuilt
from it at any time.

Layout (one folder per router, named like its log folder):
    <store>/<router>/packets-<first log ms>.parquet   one row per packet:
                                                      uid (int64), ts_ms (int64, absolute time),
                                                      size (int32, bytes), dir (int8: 1 = out/fwd, 0 = in/bwd)
    <store>/<router>/conns-<first log ms>.parquet     one row per connection: uid, conn_id, start_ms, oui,
                                                      is_iot, conn_direction, protocol, src_port, dst_port
    <store>/<router>/ech-<first log ms>.parquet       uid of the connections with an 'ech' line
    <store>/<router>/state.json                       converted log files (name, size, packets) and the
                                                      connections still open at the end of the last one

uid numbers the connections of a router in log order, exactly as new_data_feature_extractor.py did,
so conn_id = <router[:12]>_<uid>_<start ms> is the same as in the data files built from the logs.

Conversion is INCREMENTAL: each run converts only the log files not converted yet, continuing the
state of the open connections (a connection goes on from one log file to the next). Only CLOSED
files are converted: every file except the newest one of the router (the newest may still grow).
If a converted file has changed size since and all logs of the router are still on disk, the router
is converted again from scratch; otherwise this is reported.

USAGE
  python src/extractors/packet_store.py convert --logs /mnt/new-router-data --store data/packets
  python src/extractors/packet_store.py delete-logs --logs /mnt/new-router-data --store data/packets --dry-run
  python src/extractors/packet_store.py delete-logs --logs /mnt/new-router-data --store data/packets
      deletes ONLY log files that are converted, have not changed since, and whose packets are in the
      store (checked against the parquet files); the newest file of each router is never deleted.
"""
import argparse
import glob
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

FILE_RE = re.compile(r"^flows_\d+\.log$")
FLUSH_PACKETS = 4_000_000          # packets per row group while converting (bounds memory)
INT32_MAX, INT64_MAX = 2**31 - 1, 2**63 - 1
PKT_SCHEMA = pa.schema([("uid", pa.int64()), ("ts_ms", pa.int64()), ("size", pa.int32()), ("dir", pa.int8())])
CONN_COLS = ["uid", "conn_id", "start_ms", "oui", "is_iot", "conn_direction", "protocol", "src_port", "dst_port"]


def _log(m):
    print(f"[packets] {m}", flush=True)


def log_files(router_dir):
    """The router's log files in log order (as the extractors read them)."""
    mp = os.path.join(router_dir, "manifest.json")
    if os.path.exists(mp):
        try:
            with open(mp) as fh:
                files = json.load(fh).get("files", [])
            if files:
                return [os.path.join(router_dir, f) for f in files if os.path.exists(os.path.join(router_dir, f))]
        except Exception:
            pass
    return sorted(f for f in glob.glob(os.path.join(router_dir, "flows_*.log")) if FILE_RE.match(os.path.basename(f)))


def _toint(x):
    try:
        return int(x)
    except ValueError:
        return -1


def _atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def load_state(store_router):
    try:
        with open(os.path.join(store_router, "state.json")) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def store_fingerprint(store_router):
    """Changes whenever packets are added to this router's store (used to rebuild its data files)."""
    st = load_state(store_router)
    return f"{len(st.get('files', []))}:{st.get('n_packets', 0)}:{st.get('n_conns', 0)}"


def _reset(store_router):
    for f in glob.glob(os.path.join(store_router, "*.parquet")) + [os.path.join(store_router, "state.json")]:
        try:
            os.remove(f)
        except OSError:
            pass


def convert_router(router_dir, store_router, include_open=False):
    """Convert the router's closed log files not converted yet. Returns a dict of counts."""
    name = os.path.basename(router_dir.rstrip("/"))
    rid = name[:12]
    os.makedirs(store_router, exist_ok=True)
    files = log_files(router_dir)
    closed = files if include_open else files[:-1]
    st = load_state(store_router)
    done = {f["name"]: f for f in st.get("files", [])}
    # a converted file that changed: reconvert the router if every converted log is still here
    changed = [n for n, f in done.items()
               if os.path.exists(os.path.join(router_dir, n)) and os.path.getsize(os.path.join(router_dir, n)) != f["size"]]
    if changed:
        have_all = all(os.path.exists(os.path.join(router_dir, n)) for n in done)
        if have_all:
            _log(f"{name}: {len(changed)} converted log file(s) changed size -> converting the router again")
            _reset(store_router)
            st, done = {}, {}
        else:
            _log(f"WARNING {name}: converted log file(s) changed size but older logs were deleted -> "
                 f"kept as converted: {', '.join(changed[:3])}")
    todo = [f for f in closed if os.path.basename(f) not in done]
    if not todo:
        return {"router": name, "files": 0, "packets": 0, "conns": 0, "orphan": 0, "bad": 0}
    last_done = max((int(re.search(r"(\d+)", n).group(1)) for n in done), default=-1)
    late = [os.path.basename(f) for f in todo if int(re.search(r"(\d+)", os.path.basename(f)).group(1)) < last_done]
    if late:
        _log(f"WARNING {name}: {len(late)} log file(s) older than the converted ones arrived late "
             f"({late[0]}…); they are added after them (packets of connections spanning them may be orphaned)")

    # state of the open connections: local id -> [uid, start_ms, clock_ms]
    open_c = {k: list(v) for k, v in st.get("open", {}).items()}
    next_uid = int(st.get("next_uid", 0))
    tag = re.search(r"(\d+)", os.path.basename(todo[0])).group(1)
    p_pkt = os.path.join(store_router, f"packets-{tag}.parquet")
    p_con = os.path.join(store_router, f"conns-{tag}.parquet")
    p_ech = os.path.join(store_router, f"ech-{tag}.parquet")

    w = pq.ParquetWriter(p_pkt + ".tmp", PKT_SCHEMA, compression="zstd")
    buf_u, buf_t, buf_s, buf_d = [], [], [], []
    conns, ech = [], []
    n_pk = orphan = bad = 0
    file_rows = []

    def flush():
        if buf_u:
            w.write_table(pa.Table.from_arrays(
                [pa.array(buf_u, pa.int64()), pa.array(buf_t, pa.int64()),
                 pa.array(buf_s, pa.int32()), pa.array(buf_d, pa.int8())], schema=PKT_SCHEMA))
            buf_u.clear(); buf_t.clear(); buf_s.clear(); buf_d.clear()

    try:
        for fp in todo:
            n_file = 0
            size0 = os.path.getsize(fp)
            with open(fp, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    p = line.rstrip("\n").split(",")
                    tag_ = p[0]
                    try:
                        if tag_ == "pkt":
                            c = open_c.get(p[1])
                            if c is None:
                                orphan += 1
                                continue
                            # parse the whole line first: a damaged line (cut, or glued to the next one)
                            # is skipped without touching the buffers or the connection's clock
                            ts, size, d = c[2] + int(p[2]), int(p[3]), (1 if p[4].strip() == "out" else 0)
                            if not (0 <= size <= INT32_MAX and -INT64_MAX <= ts <= INT64_MAX):
                                bad += 1
                                continue
                            c[2] = ts
                            buf_u.append(c[0]); buf_t.append(ts); buf_s.append(size); buf_d.append(d)
                            n_file += 1
                        elif tag_ == "new_conn":
                            start = int(p[2])
                            rest = (p[3], p[4], p[5], p[6].lower(), _toint(p[7]), _toint(p[8]))
                            if not -INT64_MAX <= start <= INT64_MAX:
                                bad += 1
                                continue
                            uid = next_uid; next_uid += 1
                            open_c[p[1]] = [uid, start, start]
                            conns.append((uid, f"{rid}_{uid}_{start}", start) + rest)
                        elif tag_ == "ech":
                            c = open_c.get(p[1])
                            if c is not None:
                                ech.append(c[0])
                    except (IndexError, ValueError):
                        bad += 1
                    if len(buf_u) >= FLUSH_PACKETS:      # outside the try: a write error stops the router
                        flush()
            n_pk += n_file
            file_rows.append({"name": os.path.basename(fp), "size": size0, "packets": n_file})
        flush()
        w.close()
        cdf = pd.DataFrame(conns, columns=CONN_COLS)
        cdf["is_iot"] = pd.to_numeric(cdf["is_iot"], errors="coerce").fillna(0).astype("int8")
        pq.write_table(pa.Table.from_pandas(cdf, preserve_index=False), p_con + ".tmp", compression="zstd")
        pq.write_table(pa.table({"uid": pa.array(sorted(set(ech)), pa.int64())}), p_ech + ".tmp")
    except BaseException:
        try:
            w.close()
        except Exception:
            pass
        for f in (p_pkt, p_con, p_ech):
            if os.path.exists(f + ".tmp"):
                os.remove(f + ".tmp")
        raise
    for f in (p_pkt, p_con, p_ech):
        os.replace(f + ".tmp", f)
    st["files"] = st.get("files", []) + file_rows
    st["open"] = open_c
    st["next_uid"] = next_uid
    st["n_packets"] = int(st.get("n_packets", 0)) + n_pk
    st["n_conns"] = int(st.get("n_conns", 0)) + len(conns)
    _atomic_json(os.path.join(store_router, "state.json"), st)
    return {"router": name, "files": len(todo), "packets": n_pk, "conns": len(conns), "orphan": orphan, "bad": bad}


# --------------------------------------------------------------------------- #
# Reading                                                                      #
# --------------------------------------------------------------------------- #
def _parts(store_router, kind):
    def key(p):
        m = re.search(r"-(\d+)\.parquet$", p)
        return int(m.group(1)) if m else 0
    return sorted(glob.glob(os.path.join(store_router, f"{kind}-*.parquet")), key=key)


def iter_packets(store_router, batch_rows=FLUSH_PACKETS):
    """The router's packets in log order, as pandas DataFrames (uid, ts_ms, size, dir)."""
    for p in _parts(store_router, "packets"):
        for b in pq.ParquetFile(p).iter_batches(batch_size=batch_rows):
            yield b.to_pandas()


def read_conns(store_router):
    """One row per connection (uid, conn_id, start_ms, oui, ..., has_ech)."""
    parts = [pd.read_parquet(p) for p in _parts(store_router, "conns")]
    c = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=CONN_COLS)
    ech = [pd.read_parquet(p) for p in _parts(store_router, "ech")]
    ech_u = set(pd.concat(ech)["uid"].tolist()) if ech else set()
    c["has_ech"] = c["uid"].isin(ech_u).astype("int64")
    return c


def count_packets(store_router):
    return sum(pq.ParquetFile(p).metadata.num_rows for p in _parts(store_router, "packets"))


# --------------------------------------------------------------------------- #
# Deleting converted logs                                                      #
# --------------------------------------------------------------------------- #
def deletable(router_dir, store_router):
    """Log files of this router that can be deleted: converted, unchanged since, packets present in the
    store (total check), and not the newest file. Returns (files, reason-if-none)."""
    st = load_state(store_router)
    if not st.get("files"):
        return [], "not converted"
    stored = count_packets(store_router)
    if stored != int(st.get("n_packets", -1)):
        return [], f"store has {stored:,} packets, state says {st.get('n_packets'):,} -> not deleting"
    files = log_files(router_dir)
    newest = os.path.basename(files[-1]) if files else None
    out = []
    for f in st["files"]:
        path = os.path.join(router_dir, f["name"])
        if f["name"] == newest or not os.path.exists(path):
            continue
        if os.path.getsize(path) != f["size"]:
            continue
        out.append(path)
    return out, ""


def _work(t):
    rd, sr, inc = t
    try:
        return convert_router(rd, sr, include_open=inc)
    except Exception as e:
        return {"router": os.path.basename(rd), "error": str(e)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["convert", "delete-logs"])
    ap.add_argument("--logs", required=True, help="folder with one sub-folder of flows_*.log per router")
    ap.add_argument("--store", required=True, help="packet store folder")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--router-pattern", default=r"^[0-9a-fA-F]{12,}$")
    ap.add_argument("--include-open", action="store_true",
                    help="convert: also the newest file of each router (only when no more logs will come)")
    ap.add_argument("--dry-run", action="store_true", help="delete-logs: only list what would be deleted")
    args = ap.parse_args()
    rpat = re.compile(args.router_pattern)
    rdirs = sorted(os.path.join(args.logs, r) for r in os.listdir(args.logs)
                   if os.path.isdir(os.path.join(args.logs, r)) and rpat.match(r))
    if args.action == "convert":
        tot = {"files": 0, "packets": 0, "conns": 0, "orphan": 0, "bad": 0}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_work, (rd, os.path.join(args.store, os.path.basename(rd)), args.include_open))
                    for rd in rdirs]
            for fu in as_completed(futs):
                r = fu.result()
                if "error" in r:
                    _log(f"ERROR {r['router']}: {r['error']}"); continue
                for k in tot:
                    tot[k] += r[k]
        _log(f"converted {tot['files']:,} log files: {tot['packets']:,} packets, {tot['conns']:,} connections "
             f"(orphan packets {tot['orphan']:,}, bad lines {tot['bad']:,})")
        return
    n_del = n_bytes = 0
    for rd in rdirs:
        files, why = deletable(rd, os.path.join(args.store, os.path.basename(rd)))
        if why and why != "not converted":
            _log(f"{os.path.basename(rd)}: {why}")
        for f in files:
            n_bytes += os.path.getsize(f)
            n_del += 1
            if not args.dry_run:
                os.remove(f)
    _log(f"{'would delete' if args.dry_run else 'deleted'} {n_del:,} converted log files "
         f"({n_bytes / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
