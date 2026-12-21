"""
pipeline.py — downloads the new router logs from the collection server and re-runs the
anomaly-detection analyses, so the dashboard always shows recent data.

One run does, in order:
  1. SYNC     list  <server>/flows/<router>/flows_<ms>.log  and download only what is new
              (missing files, plus the last files of each router if they grew since).
  2. PREPARE  rebuild the data parquets the analyses read. Only the routers whose logs changed
              are re-extracted (per-router cache); the others are reused. Outputs are written
              to a temporary file and swapped in at the end, so the dashboard never reads a
              half-written file.
  3. ANALYSE  run each enabled analysis (KL, KDE, device-maker windows, forecasting…) when the
              data changed since its last successful run AND its 'every_hours' has passed.
              Each run lands in a NEW results folder (the scripts number them _run1, _run2…);
              only the newest 'keep' folders made by the pipeline are kept per analysis.
  4. STAMP    touch <project>/.pipeline_stamp — the dashboard sees it and reloads its data.

Nothing is done when nothing changed (unless --force). Only one pipeline command runs at a time
(lock file).

Everything is set in pipeline.toml (server URL, folders, which analyses, their options).

USAGE — everything, or one step at a time
  python pipeline.py                      # download + prepare + detect (what the hourly timer runs)
  python pipeline.py download             # 1. only download the new logs from the server
  python pipeline.py prepare              # 2. only rebuild the data files from the logs on disk
  python pipeline.py detect               # 3. only run the detection algorithms on the data files

  python pipeline.py prepare --force                    # rebuild all data files from scratch
  python pipeline.py prepare --only flows_5min          # just this data file (names: --list)
  python pipeline.py detect --only kl_5min_10min,kde_5min   # just these analyses, now
  python pipeline.py detect --force                     # every enabled analysis, even with no new data
  python pipeline.py <step> --dry-run     # show what it would do, change nothing

  When the analysis machine cannot reach the log server, download on a machine that can and send
  the logs over with ssh (set [push] target in that machine's config):
  python pipeline.py fetch  --config laptop.toml    # download + push (only the new files)
  python pipeline.py push   --config laptop.toml    # send every local log not sent yet (or grown)
  python pipeline.py push --force --config laptop.toml   # send every local log file again
  python pipeline.py push --mark-sent --config laptop.toml   # after copying the logs by hand (tar):
                                                              # record them as sent, send nothing
  python pipeline.py --list               # data files + analyses, and when each was last built / run

  With [packets] store_dir set, 'prepare' first converts the closed log files (all but the newest of
  each router) into the packet store and builds the data files from it; the converted logs can then go:
  python pipeline.py delete-logs --dry-run   # list the converted log files that would be deleted
  python pipeline.py delete-logs             # delete them (the newest file of each router is kept)
"""
import argparse
import datetime as dt
import os

try:
    import fcntl                      # Linux / macOS
except ImportError:                   # Windows (download + push on a laptop)
    fcntl = None
    import msvcrt

from . import common
from .common import atomic_json, data_fingerprint, load_json, log, now_iso
from .config import expand, load_config
from .detect import do_detect
from .download import do_download
from .prepare import do_delete_logs, do_prepare
from .push import do_push

# the default config: pipeline.toml next to pipeline.py (the folder that holds anomaly_pipeline/)
SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = ("download", "prepare", "detect")
ALL_STEPS = {"all": STEPS, "download": ("download",), "push": ("push",), "fetch": ("download", "push"),
             "prepare": ("prepare",), "detect": ("detect",), "delete-logs": ("delete-logs",)}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="pipeline.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", default="all", choices=tuple(ALL_STEPS),
                    help="all (default: download+prepare+detect) | download | prepare | detect | "
                         "push (send the downloaded logs over ssh) | fetch (download + push) | "
                         "delete-logs (delete the logs already converted to the packet store)")
    ap.add_argument("--config", default=os.path.join(SRC_DIR, "pipeline.toml"))
    ap.add_argument("--dry-run", action="store_true", help="show what would happen, change nothing")
    ap.add_argument("--force", action="store_true",
                    help="prepare: rebuild every data file from scratch; detect: run even without new data; "
                         "push: send ALL local logs, not only the new ones")
    ap.add_argument("--only", default="",
                    help="comma-separated names: data files for 'prepare', analyses for 'detect'")
    ap.add_argument("--list", action="store_true", help="list the data files and analyses, with their last run")
    ap.add_argument("--mark-sent", action="store_true",
                    help="push: record every local log as already sent, without sending (after a manual copy)")
    # older spellings, kept so existing commands keep working
    ap.add_argument("--sync-only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--no-sync", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.sync_only:
        a.step = "download"
    a.steps = ALL_STEPS[a.step]
    if a.no_sync and a.step == "all":
        a.steps = ("prepare", "detect")
    a.only_set = {x.strip() for x in a.only.split(",") if x.strip()}
    if a.only_set and a.step == "all":
        ap.error("--only needs a step: 'prepare --only …' (data files) or 'detect --only …' (analyses)")
    return a


def print_list(cfg, state):
    print(f"logs: last download {state.get('last_download', '—')}")
    print(f"data: last prepared {state.get('prepared_at', '—')}")
    for p in cfg["extract"] + cfg["prepare"]:
        out = expand(p["output"], cfg)
        when = dt.datetime.fromtimestamp(os.path.getmtime(out)).isoformat(timespec="seconds") \
            if os.path.exists(out) else "not built"
        print(f"  data      {p['name']:24s} {os.path.basename(out):36s} {when}")
    for j in cfg["jobs"]:
        js = state.get("jobs", {}).get(j["name"], {})
        print(f"  analysis  {j['name']:24s} {'on ' if j.get('enabled', True) else 'off'} "
              f"every {j.get('every_hours', 0):>3} h   last ok {js.get('ok_at', '—'):19s} "
              f"{str(js.get('minutes', '')) + ' min' if js.get('minutes') is not None else ''}")


def take_lock(state_dir):
    """The open lock file, or None when another pipeline command is running."""
    lock = open(os.path.join(state_dir, "pipeline.lock"), "w")
    try:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except (BlockingIOError, OSError):
        return None
    return lock


def write_stamp(cfg, state):
    """<project>/.pipeline_stamp: the dashboard sees it change and reloads its data."""
    pi = state.get("prepared_info") or {}
    atomic_json(os.path.join(cfg["paths"]["project_root"], ".pipeline_stamp"),
                {"updated": now_iso(), "data_until": pi.get("data_until") or state.get("last_download"),
                 "n_routers": pi.get("n_routers"), "n_log_files": pi.get("n_log_files")})


def main(argv=None):
    a = parse_args(argv)
    steps, only = a.steps, a.only_set
    cfg = load_config(a.config)
    P = cfg["paths"]
    os.makedirs(P["state_dir"], exist_ok=True)
    state_path = os.path.join(P["state_dir"], "state.json")
    state = load_json(state_path, {})

    if a.list:
        print_list(cfg, state)
        return 0

    lock = take_lock(P["state_dir"])          # held until the process ends
    if lock is None:
        print("another pipeline run is still going — try again when it has finished", flush=True)
        return 0 if a.step == "all" else 2        # the hourly timer just skips; a manual call is told

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = os.path.join(P["state_dir"], "logs", f"{stamp}_{a.step}")
    if not a.dry_run:
        os.makedirs(run_dir, exist_ok=True)
        common.LOG_FH = open(os.path.join(run_dir, "pipeline.log"), "a")
    log(f"pipeline {a.step}{' (dry run)' if a.dry_run else ''} — steps: {', '.join(steps)}")
    ok, touched = True, False

    if "download" in steps:
        ok &= do_download(cfg, a, state)
        if not a.dry_run:
            atomic_json(state_path, state)
    if "push" in steps:
        ok &= do_push(cfg, a, state)
        if not a.dry_run:
            atomic_json(state_path, state)
    if "delete-logs" in steps:
        ok &= do_delete_logs(cfg, a)
    if "prepare" in steps:
        res, rewrote = do_prepare(cfg, a, state, run_dir, only if a.step == "prepare" else set())
        ok &= res
        touched |= rewrote
        if not a.dry_run:
            atomic_json(state_path, state)
    if "detect" in steps:
        logs_fp = state.get("logs_fp", state.get("prepared_fp"))
        if a.step == "detect" and logs_fp and logs_fp != data_fingerprint(cfg)[0]:
            log("detect: note — newer logs were downloaded but not prepared yet; "
                "the analyses use the data files as they are (run 'prepare' first to include them)")
        res, ran = do_detect(cfg, a, state, state_path, run_dir, only if a.step == "detect" else set())
        ok &= res
        touched |= ran

    if touched and not a.dry_run:                  # tell the dashboard to reload
        write_stamp(cfg, state)
    if not a.dry_run:
        state["last_run"] = {"at": now_iso(), "step": a.step, "ok": ok, "log": run_dir}
        atomic_json(state_path, state)
    log(f"pipeline {a.step} end — {'OK' if ok else 'with errors'}")
    return 0 if ok else 1
