"""2. PREPARE — rebuild the data parquets: incremental per-router extraction + derived files."""
import importlib.util
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from .common import (atomic_json, data_fingerprint, load_json, log, now_iso, router_dirs,
                     router_fingerprint, run_cmd)
from .config import expand, script_path

# [[extract]] kind -> the extractor whose process_router() is reused (one router per worker)
EXTRACTOR_SCRIPT = {"flows": "extractors/new_data_feature_extractor.py",
                    "oui_series": "extractors/oui_series_extractor.py"}


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _extract_router(kind, script, rdir, out_path, bin_s):
    """Worker: one router -> one parquet part with the project's own extractor code."""
    mod = _load_module(script, f"_extractor_{kind}")
    name = os.path.basename(rdir.rstrip("/"))
    tmp = out_path + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    if kind == "flows":        # new_data_feature_extractor.process_router(dir, id, out, router_name, bin_s)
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
    code_sig = f"{os.path.getmtime(script)}:{bin_s}"          # re-extract all if the extractor changed
    if man.get("_code") != code_sig:
        man = {"_code": code_sig}

    rdirs = router_dirs(cfg)
    names = {os.path.basename(r) for r in rdirs}
    jobs = []
    for rd in rdirs:
        r = os.path.basename(rd)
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
        futs = {ex.submit(_extract_router, kind, script, rd, os.path.join(cache, r + ".parquet"), bin_s):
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
    needed = a.force or bool(only) or state.get("prepared_fp") != data_fp or any(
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
        state["prepared_fp"] = data_fp
        state["prepared_at"] = now_iso()
        state["prepared_info"] = {"n_log_files": n_files, "n_routers": len(router_dirs(cfg)),
                                  "data_until": state.get("last_download")}
    return ok, any(rewritten.values())
