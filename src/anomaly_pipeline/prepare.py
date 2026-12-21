"""2. PREPARE — rebuild the data parquets: incremental per-router extraction + derived files."""
import importlib.util
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from .common import (atomic_json, data_fingerprint, load_json, log, now_iso, router_dirs,
                     router_fingerprint, run_cmd)
from .config import expand, script_path

# [[extract]] kind -> the extractor whose process_router() / process_store() is reused (one router per worker)
EXTRACTOR_SCRIPT = {"flows": "extractors/new_data_feature_extractor.py",
                    "oui_series": "extractors/oui_series_extractor.py"}
PACKET_SCRIPT = "extractors/packet_store.py"


def store_dir(cfg):
    """The packet store folder ([packets] store_dir), or '' when the data files are built from the logs."""
    d = cfg.get("packets", {}).get("store_dir", "")
    return os.path.abspath(expand(d, cfg)) if d else ""


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _extract_router(kind, script, rdir, out_path, bin_s, store_router=""):
    """Worker: one router -> one parquet part with the project's own extractor code (from the router's
    logs, or from its packet store when store_router is given)."""
    import sys
    if os.path.dirname(script) not in sys.path:        # process_store imports packet_store next to it
        sys.path.insert(0, os.path.dirname(script))
    mod = _load_module(script, f"_extractor_{kind}")
    name = os.path.basename(rdir.rstrip("/"))
    tmp = out_path + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    if kind == "flows" and store_router:
        res = mod.process_store(store_router, name[:12], tmp, router_name=name, bin_s=bin_s)
    elif kind == "oui_series" and store_router:
        res = mod.process_store(store_router, name[:12], tmp, bin_s)
    elif kind == "flows":        # new_data_feature_extractor.process_router(dir, id, out, router_name, bin_s)
        res = mod.process_router(rdir, name[:12], tmp, router_name=name, bin_s=bin_s)
    elif kind == "oui_series":  # oui_series_extractor.process_router(dir, name, out, bin_s)
        res = mod.process_router(rdir, name[:12], tmp, bin_s)
    else:
        raise ValueError(f"unknown extract kind {kind}")
    if os.path.exists(tmp):
        os.replace(tmp, out_path)
        return True, res
    if os.path.exists(out_path):
        os.remove(out_path)                  # this router has no rows now
    return False, res


def extract(cfg, product, force=False):
    """Bring one extracted parquet up to date. Returns True if it was rewritten."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    kind, bin_s = product["kind"], int(product["bin_seconds"])
    out = expand(product["output"], cfg)
    script = script_path(cfg, EXTRACTOR_SCRIPT[kind])
    if not os.path.exists(script):
        raise SystemExit(f"extractor not found: {script}")
    cache = os.path.join(cfg["paths"]["state_dir"], "cache", product["name"])
    os.makedirs(cache, exist_ok=True)
    man_path = os.path.join(cache, "manifest.json")
    man = load_json(man_path, {})
    fpat = re.compile(cfg["server"]["file_pattern"])
    sdir = store_dir(cfg)
    code_sig = f"{os.path.getmtime(script)}:{bin_s}" + (":store" if sdir else "")   # re-extract all if the extractor changed
    if man.get("_code") != code_sig:
        man = {"_code": code_sig}

    rdirs = router_dirs(cfg)
    names = {os.path.basename(r) for r in rdirs}
    jobs = []
    for rd in rdirs:
        r = os.path.basename(rd)
        if sdir:
            fp = "store:" + _PS(cfg).store_fingerprint(os.path.join(sdir, r))
        else:
            fp, _ = router_fingerprint(rd, fpat)
        if force or man.get(r, {}).get("fp") != fp:
            jobs.append((rd, r, fp))
    gone = [r for r in man if not r.startswith("_") and r not in names]
    if not jobs and not gone and os.path.exists(out):
        log(f"prepare: {product['name']}: up to date")
        return False
    log(f"prepare: {product['name']}: extracting {len(jobs)} of {len(rdirs)} routers")
    for r in gone:
        man.pop(r, None)
        try:
            os.remove(os.path.join(cache, r + ".parquet"))
        except OSError:
            pass

    workers = int(cfg["general"]["workers"])
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_extract_router, kind, script, rd, os.path.join(cache, r + ".parquet"), bin_s,
                          os.path.join(sdir, r) if sdir else ""):
                (r, fp) for rd, r, fp in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            r, fp = futs[fu]
            try:
                has_rows, _res = fu.result()
                man[r] = {"fp": fp, "rows": bool(has_rows), "at": now_iso()}
            except Exception as e:
                log(f"prepare: {product['name']}: router {r} failed: {e}")
                man.pop(r, None)
            if i % 50 == 0 or i == len(futs):
                log(f"prepare: {product['name']}: {i}/{len(futs)} routers ({time.time() - t0:.0f}s)")
    atomic_json(man_path, man)

    parts = [os.path.join(cache, r + ".parquet") for r in sorted(names)
             if man.get(r, {}).get("rows") and os.path.exists(os.path.join(cache, r + ".parquet"))]
    if not parts:
        log(f"prepare: {product['name']}: no rows extracted"); return False
    schema = pa.unify_schemas([pq.read_schema(p) for p in parts], promote_options="permissive")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out + ".tmp"
    n_rows = 0
    with pq.ParquetWriter(tmp, schema) as w:
        for p in parts:
            t = pq.read_table(p)
            cols = [t.column(f.name).cast(f.type) if f.name in t.column_names
                    else pa.nulls(len(t), f.type) for f in schema]
            w.write_table(pa.Table.from_arrays(cols, schema=schema))
            n_rows += len(t)
    os.replace(tmp, out)
    log(f"prepare: {product['name']}: wrote {os.path.basename(out)} — {n_rows:,} rows from "
        f"{len(parts)} routers ({time.time() - t0:.0f}s)")
    return True


def _PS(cfg):
    """The packet_store module of this project."""
    import sys
    script = script_path(cfg, PACKET_SCRIPT)
    if os.path.dirname(script) not in sys.path:
        sys.path.insert(0, os.path.dirname(script))
    import packet_store
    return packet_store


def _convert_one(script, rdir, store_router):
    import sys
    if os.path.dirname(script) not in sys.path:
        sys.path.insert(0, os.path.dirname(script))
    import packet_store
    return packet_store.convert_router(rdir, store_router)


def convert_packets(cfg):
    """[packets]: convert the closed log files not converted yet into the packet store (every file of a
    router except its newest, which may still grow). Returns (ok, number of files converted)."""
    sdir = store_dir(cfg)
    script = script_path(cfg, PACKET_SCRIPT)
    rdirs = router_dirs(cfg)
    os.makedirs(sdir, exist_ok=True)
    t0, ok = time.time(), True
    tot = {"files": 0, "packets": 0, "conns": 0, "orphan": 0, "bad": 0}
    with ProcessPoolExecutor(max_workers=int(cfg["general"]["workers"])) as ex:
        futs = {ex.submit(_convert_one, script, rd, os.path.join(sdir, os.path.basename(rd))): rd for rd in rdirs}
        for fu in as_completed(futs):
            try:
                r = fu.result()
                for k in tot:
                    tot[k] += r[k]
            except Exception as e:
                ok = False
                log(f"prepare: packets: router {os.path.basename(futs[fu])} failed: {e}")
    if tot["files"]:
        log(f"prepare: packets: converted {tot['files']:,} log files of {len(rdirs)} routers — "
            f"{tot['packets']:,} packets, {tot['conns']:,} connections "
            f"(orphan packets {tot['orphan']:,}, bad lines {tot['bad']:,}) ({time.time() - t0:.0f}s)")
    else:
        log("prepare: packets: no closed log file to convert")
    return ok, tot["files"]


def store_fingerprint(cfg):
    """What the data files are built from when the packet store is on (changes only when packets are added)."""
    import hashlib
    sdir, PS = store_dir(cfg), _PS(cfg)
    h = hashlib.sha1()
    for rd in router_dirs(cfg):
        r = os.path.basename(rd)
        h.update(f"{r}:{PS.store_fingerprint(os.path.join(sdir, r))}\n".encode())
    return h.hexdigest()


def do_delete_logs(cfg, a):
    """'delete-logs': delete the log files already in the packet store (unchanged since, packets counted in
    the store); the newest file of each router is always kept. --dry-run only lists them."""
    sdir = store_dir(cfg)
    if not sdir:
        log("delete-logs: [packets] store_dir is not set — nothing is deleted"); return False
    PS = _PS(cfg)
    n, size = 0, 0
    for rd in router_dirs(cfg):
        files, why = PS.deletable(rd, os.path.join(sdir, os.path.basename(rd)))
        if why and why != "not converted":
            log(f"delete-logs: {os.path.basename(rd)}: {why}")
        for f in files:
            size += os.path.getsize(f)
            n += 1
            if not a.dry_run:
                os.remove(f)
    log(f"delete-logs: {'would delete' if a.dry_run else 'deleted'} {n:,} converted log files ({size / 1e9:.2f} GB)")
    return True


def run_prepare_step(cfg, step, run_dir):
    """A derived file made by a project script (e.g. series_to_windows). The script writes '{tmp}',
    which replaces 'output' only if the script succeeds."""
    out = expand(step["output"], cfg)
    tmp = out + ".tmp"
    args = expand(step.get("args", []), cfg, {"tmp": tmp, "out": out})
    cmd = [cfg["paths"]["python"], script_path(cfg, step["script"])] + args
    rc = run_cmd(cmd, cfg, os.path.join(run_dir, f"prepare_{step['name']}.log"),
                 timeout_h=float(step.get("timeout_hours", 2)))
    if rc != 0 or not os.path.exists(tmp):
        log(f"prepare: {step['name']}: FAILED (exit {rc}) — kept the previous {os.path.basename(out)}")
        return False
    os.replace(tmp, out)
    log(f"prepare: {step['name']}: wrote {os.path.basename(out)}")
    return True


def do_prepare(cfg, a, state, run_dir, only):
    """The 'prepare' step: rebuild the data files. Returns (ok, rewritten_anything)."""
    data_fp, n_files = data_fingerprint(cfg)
    if not n_files:
        log("prepare: no log files on disk — run the download first"); return False, False
    items = [p for p in cfg["extract"] + cfg["prepare"] if p.get("enabled", True)]
    if only:
        unknown = only - {p["name"] for p in items}
        if unknown:
            log(f"prepare: unknown name(s) {', '.join(sorted(unknown))} — "
                f"choose from {', '.join(p['name'] for p in items)}")
            return False, False
    pick = (lambda name: name in only) if only else (lambda name: True)
    sdir = store_dir(cfg)
    # the logs as they were at the last preparation (older states: prepared_fp, built from the logs)
    logs_fp = state.get("logs_fp", state.get("prepared_fp"))
    needed = a.force or bool(only) or logs_fp != data_fp or any(
        not os.path.exists(expand(p["output"], cfg)) for p in items)
    if not needed:
        log("prepare: no new logs since the last preparation — nothing to do (use --force to rebuild)")
        return True, False
    if a.dry_run:
        for p in items:
            if pick(p["name"]):
                log(f"  would rebuild {p['name']} -> {os.path.basename(expand(p['output'], cfg))}")
        return True, False
    ok, rewritten = True, {}
    try:
        if sdir:
            ok_c, _n = convert_packets(cfg)
            ok &= ok_c
        for p in cfg["extract"]:
            if p.get("enabled", True) and pick(p["name"]):
                rewritten[p["name"]] = extract(cfg, p, force=a.force)
        for step in cfg["prepare"]:
            if not step.get("enabled", True) or not pick(step["name"]):
                continue
            if rewritten.get(step.get("after")) or a.force or step["name"] in only or \
                    not os.path.exists(expand(step["output"], cfg)):
                res = run_prepare_step(cfg, step, run_dir)
                ok &= res
                rewritten[step["name"]] = res
    except Exception as e:
        log(f"prepare: FAILED: {e}")
        return False, any(rewritten.values())
    if ok and not only:                      # everything is now built from these logs
        state["logs_fp"] = data_fp
        # what the analyses see: with the packet store, the store (unchanged while only the newest,
        # still open log file of a router grows, or when converted logs are deleted)
        state["prepared_fp"] = store_fingerprint(cfg) if sdir else data_fp
        state["prepared_at"] = now_iso()
        state["prepared_info"] = {"n_log_files": n_files, "n_routers": len(router_dirs(cfg)),
                                  "data_until": state.get("last_download")}
    return ok, any(rewritten.values())
