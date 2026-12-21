"""Small helpers shared by every pipeline step."""
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import subprocess
import time

LOG_FH = None          # set by cli.main(): the run's pipeline.log (None = console only)


def log(msg):
    line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    if LOG_FH is not None:
        LOG_FH.write(line + "\n"); LOG_FH.flush()


def now_iso():
    return dt.datetime.now().isoformat(timespec="seconds")


def human(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or u == "TB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
    os.replace(tmp, path)


def load_json(path, default):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# ----------------------------------------------------------------------------------------------
# log files: flows_<unix ms>.log, one folder per router
# ----------------------------------------------------------------------------------------------
def file_time_s(name):
    """flows_<unix ms>.log -> unix seconds (None if the name has no timestamp)."""
    m = re.search(r"(\d{12,})", name)
    return int(m.group(1)) / 1000 if m else None


def file_order(name):
    m = re.search(r"(\d+)", name)
    return (int(m.group(1)) if m else 0, name)


def router_dirs(cfg):
    d = cfg["paths"]["logs_dir"]
    rpat = re.compile(cfg["server"]["router_pattern"])
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, r) for r in os.listdir(d)
                  if os.path.isdir(os.path.join(d, r)) and rpat.match(r))


def router_fingerprint(rdir, fpat):
    files = sorted((f for f in os.listdir(rdir) if fpat.match(f)), key=file_order)
    h = hashlib.sha1()
    for f in files:
        h.update(f"{f}:{os.path.getsize(os.path.join(rdir, f))}\n".encode())
    return h.hexdigest(), len(files)


def data_fingerprint(cfg):
    fpat = re.compile(cfg["server"]["file_pattern"])
    h, n_files = hashlib.sha1(), 0
    for rd in router_dirs(cfg):
        fp, n = router_fingerprint(rd, fpat)
        h.update(f"{os.path.basename(rd)}:{fp}\n".encode()); n_files += n
    return h.hexdigest(), n_files


# ----------------------------------------------------------------------------------------------
# running a project script (prepare steps and analyses)
# ----------------------------------------------------------------------------------------------
def run_cmd(cmd, cfg, log_path, timeout_h):
    """Run cmd from the project root, output appended to log_path; killed after timeout_h hours.
    Returns the exit code (-9 when killed)."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    log(f"  $ {' '.join(shlex.quote(c) for c in cmd)}")
    with open(log_path, "a") as fh:
        fh.write(f"# {now_iso()}  {' '.join(shlex.quote(c) for c in cmd)}\n"); fh.flush()
        try:
            p = subprocess.Popen(cmd, cwd=cfg["paths"]["project_root"], env=env, stdout=fh,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            return p.wait(timeout=timeout_h * 3600 if timeout_h > 0 else None)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 15); time.sleep(10)
            try:
                os.killpg(p.pid, 9)
            except ProcessLookupError:
                pass
            fh.write(f"\n# KILLED: longer than {timeout_h} h\n")
            return -9
