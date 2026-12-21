"""3. DETECT — run each analysis that is due; keep only its newest runs."""
import datetime as dt
import os
import shutil
import time

from .common import atomic_json, data_fingerprint, load_json, log, now_iso, run_cmd
from .config import expand, script_path


def list_dirs(path):
    try:
        return {d for d in os.listdir(path)          # '_filter_cache' etc. are not runs
                if os.path.isdir(os.path.join(path, d)) and not d.startswith(("_", "."))}
    except OSError:
        return set()


def job_due(job, jstate, data_fp, force):
    """(due, why) for one analysis."""
    if force:
        return True, "forced"
    if jstate.get("data_fp") == data_fp:
        return False, "no new data since its last run"
    every = float(job.get("every_hours", 0))
    failed = jstate.get("failed_at")
    if failed and failed > (jstate.get("ok_at") or ""):      # don't hammer a failing analysis every hour
        age_h = (dt.datetime.now() - dt.datetime.fromisoformat(failed)).total_seconds() / 3600
        wait = max(every, 1.0)
        if age_h < wait:
            return False, f"failed {age_h:.1f} h ago, retrying after {wait:g} h"
    last = jstate.get("ok_at")
    if every and last:
        age_h = (dt.datetime.now() - dt.datetime.fromisoformat(last)).total_seconds() / 3600
        if age_h < every:
            return False, f"ran {age_h:.1f} h ago (every {every:g} h)"
    return True, "new data"


def run_job(cfg, job, run_dir, data_info, state):
    """Run one analysis; mark its new run folders, delete a failed run, prune old runs."""
    name = job["name"]
    results = expand(job["results"], cfg) if job.get("results") else None   # where its run folders appear
    needs = [expand(n, cfg) for n in job.get("needs", [])]
    missing = [n for n in needs if not os.path.exists(n)]
    if missing:
        log(f"detect: {name}: SKIPPED — missing {', '.join(missing)}")
        return False
    before = list_dirs(results) if results else set()
    cmd = [cfg["paths"]["python"], script_path(cfg, job["script"])] + expand(job.get("args", []), cfg)
    t0 = time.time()
    log(f"detect: {name}: starting")
    rc = run_cmd(cmd, cfg, os.path.join(run_dir, f"{name}.log"), float(job.get("timeout_hours", 12)))
    new = sorted(list_dirs(results) - before) if results else []
    js = state.setdefault("jobs", {}).setdefault(name, {})
    if rc != 0:
        log(f"detect: {name}: FAILED (exit {rc}) after {(time.time() - t0) / 60:.0f} min — see {run_dir}/{name}.log")
        for d in new:                                     # don't leave a half-written run in the dashboard
            shutil.rmtree(os.path.join(results, d), ignore_errors=True)
        js["failed_at"] = now_iso()
        return False
    for d in new:
        atomic_json(os.path.join(results, d, "pipeline_run.json"),
                    {"job": name, "finished": now_iso(), **data_info})
    js.update({"ok_at": now_iso(), "data_fp": data_info["data_fp"],
               "minutes": round((time.time() - t0) / 60, 1)})
    keep = int(job.get("keep", 0))
    if keep > 0 and new:
        runs = js.setdefault("runs", []) + [os.path.join(results, d) for d in new]
        while len(runs) > keep:
            old = runs.pop(0)
            if load_json(os.path.join(old, "pipeline_run.json"), {}).get("job") == name:   # only its own runs
                shutil.rmtree(old, ignore_errors=True)
                log(f"detect: {name}: removed old run {os.path.basename(old)}")
        js["runs"] = runs
    log(f"detect: {name}: done in {(time.time() - t0) / 60:.0f} min"
        + (f" -> {', '.join(new)}" if new else ""))
    return True


def do_detect(cfg, a, state, state_path, run_dir, only):
    """The 'detect' step: run the analyses on the data files as they are now. Returns (ok, ran_anything)."""
    names = {j["name"] for j in cfg["jobs"]}
    if only - names:
        log(f"detect: unknown analysis {', '.join(sorted(only - names))} — choose from {', '.join(names)}")
        return False, False
    # an analysis is 'due' when the PREPARED data changed since it last ran (not merely the logs)
    data_fp = state.get("prepared_fp") or data_fingerprint(cfg)[0]
    info = dict(state.get("prepared_info") or {}, data_fp=data_fp)
    ok, ran = True, False
    for job in cfg["jobs"]:
        if only and job["name"] not in only:
            continue
        if not job.get("enabled", True) and job["name"] not in only:
            continue
        due, why = job_due(job, state.get("jobs", {}).get(job["name"], {}), data_fp, a.force or bool(only))
        if not due:
            log(f"detect: {job['name']}: skip ({why})")
            continue
        if a.dry_run:
            log(f"  would run {job['name']} ({why})"); continue
        res = run_job(cfg, job, run_dir, info, state)
        ok &= res
        ran |= res
        atomic_json(state_path, state)                     # progress survives a crash mid-way
    return ok, ran
