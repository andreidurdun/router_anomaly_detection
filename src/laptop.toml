#!/usr/bin/env python3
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
  the logs over with scp (set [push] target in that machine's config):
  python pipeline.py fetch  --config laptop.toml    # download + push (only the new files)
  python pipeline.py push   --config laptop.toml    # retry sending what is still pending
  python pipeline.py push --force --config laptop.toml   # send every local log file
  python pipeline.py --list               # data files + analyses, and when each was last built / run
"""
import argparse
import datetime as dt
try:
    import fcntl                      # Linux / macOS
except ImportError:                   # Windows (download + push on a laptop)
    fcntl = None
    import msvcrt
import hashlib
import html.parser
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

try:
    import tomllib
except ModuleNotFoundError:          # Python < 3.11
    import tomli as tomllib          # pip install tomli

HERE = os.path.dirname(os.path.abspath(__file__))
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,200}$")   # names coming from the server
LOG_FH = None


# ----------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------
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
# config
# ----------------------------------------------------------------------------------------------
def load_config(path):
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    p = cfg.setdefault("paths", {})
    root = os.path.abspath(os.path.expanduser(p.get("project_root", "/mnt/anomaly_detection")))
    p["project_root"] = root
    p.setdefault("src_dir", os.path.join(root, "src"))
    p.setdefault("logs_dir", "/mnt/new-router-data")
    p.setdefault("data_dir", os.path.join(root, "data", "parquet"))
    p.setdefault("results_dir", os.path.join(root, "results"))
    p.setdefault("python", sys.executable)
    p.setdefault("state_dir", os.path.join(root, ".pipeline"))
    for k in ("src_dir", "logs_dir", "data_dir", "results_dir", "state_dir", "python"):
        p[k] = os.path.expanduser(str(p[k]).replace("{root}", root))
        if k != "python" or os.sep in p[k]:
            p[k] = os.path.abspath(p[k])
    if os.sep in p["python"] and not os.path.exists(p["python"]):
        print(f"WARNING: paths.python not found ({p['python']}); using {sys.executable}", flush=True)
        p["python"] = sys.executable
    s = cfg.setdefault("server", {})
    s.setdefault("url", "")
    s.setdefault("router_pattern", r"^[0-9a-fA-F]{12,}$")
    s.setdefault("file_pattern", r"^flows_\d+\.log$")
    s.setdefault("recheck_last", 2)
    s.setdefault("workers", 16)
    s.setdefault("timeout_s", 60)
    s.setdefault("listing_timeout_s", 300)
    s.setdefault("assume_complete_hours", 2)
    s.setdefault("retries", 3)
    s.setdefault("since", "")                 # ignore server files older than this date (YYYY-MM-DD)
    s.setdefault("username", "")
    s.setdefault("password_env", "FLOWS_SERVER_PASSWORD")
    u = cfg.setdefault("push", {})
    u.setdefault("target", "")                # user@host:/folder  (empty = no push)
    u.setdefault("port", 22)
    u.setdefault("ssh_options", [])
    u.setdefault("batch_mode", True)          # never wait for a password (needed when it runs on a schedule)
    u.setdefault("files_per_call", 100)
    cfg.setdefault("extract", [])
    cfg.setdefault("prepare", [])
    cfg.setdefault("jobs", [])
    cfg.setdefault("general", {}).setdefault("workers", min(8, os.cpu_count() or 1))
    return cfg


def expand(value, cfg, extra=None):
    """'{root}', '{data}', '{results}', '{src}', '{logs}', '{python}' (+ extra) inside config strings."""
    p = cfg["paths"]
    names = {"root": p["project_root"], "data": p["data_dir"], "results": p["results_dir"],
             "src": p["src_dir"], "logs": p["logs_dir"], "python": p["python"]}
    names.update(extra or {})
    if isinstance(value, list):
        return [expand(v, cfg, extra) for v in value]
    return str(value).format(**names)


# ----------------------------------------------------------------------------------------------
# 1. SYNC — HTTP directory listing (python -m http.server, nginx autoindex, apache…)
# ----------------------------------------------------------------------------------------------
class _Links(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.hrefs.append(v)


class Http:
    def __init__(self, scfg):
        self.timeout = float(scfg["timeout_s"])
        self.list_timeout = float(scfg.get("listing_timeout_s", 300))   # big listings are built slowly
        self.retries = int(scfg["retries"])
        handlers = []
        user = scfg.get("username") or ""
        if user:
            pw = os.environ.get(scfg.get("password_env") or "", "")
            mgr = urllib.request.HTTPPasswordMgrWithDefaultRealm()
            mgr.add_password(None, scfg["url"], user, pw)
            handlers.append(urllib.request.HTTPBasicAuthHandler(mgr))
        self.opener = urllib.request.build_opener(*handlers)
        self.opener.addheaders = [("User-Agent", "anomaly-pipeline/1.0")]

    def _retry(self, fn, url, what):
        last = None
        for i in range(self.retries):
            t = time.time()
            try:
                return fn()
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                last = e
                if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404):
                    raise RuntimeError(f"{what} {url}: HTTP {e.code}") from e
                log(f"  {what} {url}: attempt {i + 1}/{self.retries} failed after {time.time() - t:.0f}s ({e})")
                time.sleep(min(30, 2 ** i))
        raise RuntimeError(f"{what} {url}: {last}")

    def listing(self, url):
        """Names linked from a directory listing: (dirs, files). Only plain child names are kept."""
        def go():
            with self.opener.open(url, timeout=self.list_timeout) as r:
                return r.read().decode("utf-8", "replace")
        page = self._retry(go, url, "listing")
        p = _Links(); p.feed(page)
        dirs, files = [], []
        for h in p.hrefs:
            h = h.split("?", 1)[0].split("#", 1)[0]
            if not h or h.startswith(("/", "..", ".")) or "://" in h:
                continue
            is_dir = h.endswith("/")
            name = urllib.parse.unquote(h.rstrip("/"))
            if "/" in name or not SAFE_NAME.match(name):
                continue
            (dirs if is_dir else files).append(name)
        return sorted(set(dirs)), sorted(set(files))

    def size(self, url):
        def go():
            req = urllib.request.Request(url, method="HEAD")
            with self.opener.open(req, timeout=self.timeout) as r:
                cl = r.headers.get("Content-Length")
                return int(cl) if cl is not None else None
        return self._retry(go, url, "size check")

    def download(self, url, dest):
        """Stream to dest.part, check the length, then rename into place. Returns bytes written."""
        tmp = dest + ".part"

        def go():
            with self.opener.open(url, timeout=self.timeout) as r, open(tmp, "wb") as fh:
                want = r.headers.get("Content-Length")
                n = 0
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    fh.write(b); n += len(b)
            if want is not None and n != int(want):
                raise OSError(f"short download {n} of {want} bytes")
            return n
        try:
            n = self._retry(go, url, "download")
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        os.replace(tmp, dest)
        return n


def _file_time_s(name):
    """flows_<unix ms>.log -> unix seconds (None if the name has no timestamp)."""
    m = re.search(r"(\d{12,})", name)
    return int(m.group(1)) / 1000 if m else None


def sync(cfg, dry_run=False):
    """Download new/grown log files. Returns {router: [changed file names]}.

    Requests made: 1 listing per router, plus a size check (HEAD) ONLY for files that may still be
    growing: each router's newest file, and a file that was the newest at the previous sync (checked
    once more after a newer one appeared). Files older than server.assume_complete_hours are not
    re-checked at all, so quiet routers cost just their listing."""
    s, logs_dir = cfg["server"], cfg["paths"]["logs_dir"]
    base = s["url"].rstrip("/") + "/"
    if not s["url"]:
        raise RuntimeError("server.url is empty in the config.")
    rpat, fpat = re.compile(s["router_pattern"]), re.compile(s["file_pattern"])
    complete_s = float(s.get("assume_complete_hours", 6)) * 3600
    since_s = None
    if s.get("since"):
        since_s = dt.datetime.fromisoformat(str(s["since"])).timestamp()
    open_path = os.path.join(cfg["paths"]["state_dir"], "sync_open.json")
    open_prev = load_json(open_path, None)          # router -> files that might still grow
    http = Http(s)
    t0 = time.time()
    log(f"sync: listing {base} …")
    routers, _ = http.listing(base)
    routers = [r for r in routers if rpat.match(r)]
    log(f"sync: {len(routers)} routers on the server (list in {time.time() - t0:.1f}s)")
    os.makedirs(logs_dir, exist_ok=True)
    now_s = time.time()
    n_head = [0]

    def local_sizes(r):
        try:
            with os.scandir(os.path.join(logs_dir, r)) as it:
                return {e.name: e.stat().st_size for e in it if e.is_file()}
        except OSError:
            return {}

    def plan_router(r):
        _, files = http.listing(base + urllib.parse.quote(r) + "/")
        files = sorted((f for f in files if fpat.match(f)), key=_file_order)
        if since_s is not None:                       # older files are already where they are needed
            files = [f for f in files if (_file_time_s(f) or since_s) >= since_s]
        have = local_sizes(r)
        if open_prev is None:                        # first sync with this version: the last N files
            maybe_open = set(files[-int(s["recheck_last"]):]) if int(s["recheck_last"]) > 0 else set()
        else:
            maybe_open = set(open_prev.get(r, [])) | set(files[-1:])
        # every RECENT file may still be growing (uploads can finish after a newer file appears)
        maybe_open |= {f for f in files if (_file_time_s(f) or 0) > now_s - complete_s}
        prev_r = set(files) if open_prev is None else set(open_prev.get(r, []))
        todo, still_open = [], []
        for f in files:
            url = base + urllib.parse.quote(r) + "/" + urllib.parse.quote(f)
            lp = os.path.join(logs_dir, r, f)
            if f not in have:
                todo.append((f, url, lp, "new"))
                ft = _file_time_s(f)
                if f == files[-1] or (ft is not None and now_s - ft <= complete_s):
                    still_open.append(f)              # just downloaded and recent: may still grow
                continue
            if f not in maybe_open:
                continue
            ft = _file_time_s(f)
            old = ft is not None and now_s - ft > complete_s
            if old and f not in prev_r:               # old, already confirmed complete: no request
                continue
            n_head[0] += 1
            rs = http.size(url)                       # may still be growing
            if rs is not None and rs != have[f]:
                todo.append((f, url, lp, "grown"))
            if not old:
                still_open.append(f)                  # recent: check again next time
            elif rs is not None and rs != have[f]:
                still_open.append(f)                  # it grew: check once more next time
        return r, len(files), todo, still_open

    plans, errors, open_now = [], [], {}
    t1 = time.time()
    with ThreadPoolExecutor(max_workers=int(s["workers"])) as ex:
        futs = {ex.submit(plan_router, r): r for r in routers}
        step = max(25, len(futs) // 10)
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                r, n, todo_r, op = fu.result()
                plans.append((r, n, todo_r))
                if op:
                    open_now[r] = op
            except Exception as e:
                errors.append(futs[fu]); log(f"sync: cannot list router {futs[fu]}: {e}")
            if i % step == 0 or i == len(futs):
                log(f"sync: checked {i}/{len(futs)} routers ({time.time() - t1:.0f}s)")
    todo = [(r, *t) for r, _n, ts in plans for t in ts]
    n_new = sum(1 for t in todo if t[4] == "new")
    log(f"sync: {sum(n for _r, n, _t in plans):,} files on the server; to download: {n_new} new, "
        f"{len(todo) - n_new} grown  [check took {time.time() - t1:.0f}s: {len(routers)} listings + "
        f"{n_head[0]} size checks, {int(s['workers'])} in parallel]")
    if dry_run:
        for r, f, _u, _lp, why in todo[:50]:
            log(f"  would download {r}/{f} ({why})")
        if len(todo) > 50:
            log(f"  … and {len(todo) - 50} more")
        return {}

    changed, total = {}, 0
    t2 = time.time()

    def get(item):
        r, f, url, lp, _why = item
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        return item, http.download(url, lp)

    with ThreadPoolExecutor(max_workers=int(s["workers"])) as ex:
        futs = [ex.submit(get, t) for t in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                (r, f, *_), n = fu.result()
                changed.setdefault(r, []).append(f); total += n
            except Exception as e:
                log(f"sync: download failed: {e}")
                errors.append("download")
            if i % 200 == 0:
                log(f"sync: {i}/{len(todo)} files ({time.time() - t2:.0f}s)")
    if not errors:
        atomic_json(open_path, open_now)
    log(f"sync: downloaded {sum(len(v) for v in changed.values())} files ({human(total)}) "
        f"for {len(changed)} routers in {time.time() - t2:.0f}s" + (f"; {len(errors)} errors" if errors else ""))
    return changed


def _file_order(name):
    m = re.search(r"(\d+)", name)
    return (int(m.group(1)) if m else 0, name)


# ----------------------------------------------------------------------------------------------
# 2. PREPARE — incremental per-router extraction + derived files
# ----------------------------------------------------------------------------------------------
def router_dirs(cfg):
    d = cfg["paths"]["logs_dir"]
    rpat = re.compile(cfg["server"]["router_pattern"])
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, r) for r in os.listdir(d)
                  if os.path.isdir(os.path.join(d, r)) and rpat.match(r))


def router_fingerprint(rdir, fpat):
    files = sorted((f for f in os.listdir(rdir) if fpat.match(f)), key=_file_order)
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


EXTRACTOR_SCRIPT = {"flows": "new_data_feature_extractor.py", "oui_series": "oui_series_extractor.py"}


def extract(cfg, product, force=False):
    """Bring one extracted parquet up to date. Returns True if it was rewritten."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    kind, bin_s = product["kind"], int(product["bin_seconds"])
    out = expand(product["output"], cfg)
    script = os.path.join(cfg["paths"]["src_dir"], EXTRACTOR_SCRIPT[kind])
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
    cmd = [cfg["paths"]["python"], os.path.join(cfg["paths"]["src_dir"], step["script"])] + args
    rc = run_cmd(cmd, cfg, os.path.join(run_dir, f"prepare_{step['name']}.log"),
                 timeout_h=float(step.get("timeout_hours", 2)))
    if rc != 0 or not os.path.exists(tmp):
        log(f"prepare: {step['name']}: FAILED (exit {rc}) — kept the previous {os.path.basename(out)}")
        return False
    os.replace(tmp, out)
    log(f"prepare: {step['name']}: wrote {os.path.basename(out)}")
    return True


# ----------------------------------------------------------------------------------------------
# 3. ANALYSE
# ----------------------------------------------------------------------------------------------
def run_cmd(cmd, cfg, log_path, timeout_h):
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


def list_dirs(path):
    try:
        return {d for d in os.listdir(path)          # '_filter_cache' etc. are not runs
                if os.path.isdir(os.path.join(path, d)) and not d.startswith(("_", "."))}
    except OSError:
        return set()


def job_due(job, jstate, data_fp, force):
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
    name = job["name"]
    results = expand(job["results"], cfg) if job.get("results") else None   # where its run folders appear
    needs = [expand(n, cfg) for n in job.get("needs", [])]
    missing = [n for n in needs if not os.path.exists(n)]
    if missing:
        log(f"detect: {name}: SKIPPED — missing {', '.join(missing)}")
        return False
    before = list_dirs(results) if results else set()
    cmd = [cfg["paths"]["python"], os.path.join(cfg["paths"]["src_dir"], job["script"])] + \
        expand(job.get("args", []), cfg)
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


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------
STEPS = ("download", "prepare", "detect")
ALL_STEPS = {"all": STEPS, "download": ("download",), "push": ("push",), "fetch": ("download", "push"),
             "prepare": ("prepare",), "detect": ("detect",)}


def pending_path(cfg):
    return os.path.join(cfg["paths"]["state_dir"], "push_pending.json")


def do_download(cfg, a, state):
    if not cfg["server"]["url"]:
        log("download: skipped — no server.url in the config (logs arrive by copy)")
        return True
    try:
        changed = sync(cfg, dry_run=a.dry_run)
        if changed and not a.dry_run:
            state["last_download"] = now_iso()
            if cfg["push"]["target"]:                  # remember what still has to be sent
                pend = load_json(pending_path(cfg), {})
                for r, fs in changed.items():
                    pend[r] = sorted(set(pend.get(r, [])) | set(fs), key=_file_order)
                atomic_json(pending_path(cfg), pend)
        return True
    except Exception as e:
        log(f"download: FAILED: {e}")
        return False


def do_push(cfg, a, state):
    """Send the downloaded logs to the analysis machine with scp: only what was downloaded since the last
    successful push (kept in push_pending.json, so a failed push is retried next time). --force = all."""
    u, logs_dir = cfg["push"], cfg["paths"]["logs_dir"]
    if not u["target"] or ":" not in u["target"]:
        log("push: set push.target = \"user@host:/folder\" in the config"); return False
    host, rdir = u["target"].split(":", 1)
    rdir = rdir.rstrip("/") or "/"
    if a.force:
        pend = {}
        for rd in router_dirs(cfg):
            fs = sorted((f for f in os.listdir(rd) if re.match(cfg["server"]["file_pattern"], f)), key=_file_order)
            if fs:
                pend[os.path.basename(rd)] = fs
    else:
        pend = load_json(pending_path(cfg), {})
    n = sum(len(v) for v in pend.values())
    if not n:
        log("push: nothing new to send"); return True
    log(f"push: {n} files of {len(pend)} routers -> {u['target']}")
    if a.dry_run:
        return True
    opts = (["-o", "BatchMode=yes"] if u["batch_mode"] else []) + [str(o) for o in u["ssh_options"]]
    ssh = ["ssh", "-p", str(u["port"])] + opts + [host]
    scp = ["scp", "-q", "-p", "-P", str(u["port"])] + opts
    # 1) create the router folders that may not exist yet (one ssh call)
    dirs = " ".join(shlex.quote(f"{rdir}/{r}") for r in pend)
    t0 = time.time()
    r = subprocess.run(ssh + [f"mkdir -p {dirs}"], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        log(f"push: FAILED to reach {host}: {(r.stderr or r.stdout).strip()[:300]}"); return False
    # 2) copy, router by router, in batches
    ok, sent = True, 0
    for router, files in list(pend.items()):
        done = []
        k = int(u["files_per_call"])
        for i in range(0, len(files), k):
            batch = [f for f in files[i:i + k] if os.path.exists(os.path.join(logs_dir, router, f))]
            if not batch:
                done += files[i:i + k]; continue
            # relative paths from the logs folder: no 'C:' drive letter that scp could take for a host
            cmd = scp + [f"{router}/{f}" for f in batch] + [f"{host}:{rdir}/{router}/"]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, cwd=logs_dir)
            if r.returncode != 0:
                log(f"push: {router}: scp failed: {(r.stderr or r.stdout).strip()[:300]}")
                ok = False; break
            done += files[i:i + k]; sent += len(batch)
        left = [f for f in files if f not in set(done)]
        if left:
            pend[router] = left
        else:
            pend.pop(router, None)
        if not a.force:
            atomic_json(pending_path(cfg), pend)          # progress is kept even if a later router fails
    if ok:
        state["last_push"] = now_iso()
    log(f"push: sent {sent} files in {time.time() - t0:.0f}s" + ("" if ok else " — the rest will be retried next time"))
    return ok


def do_prepare(cfg, a, state, run_dir, only):
    """Rebuild the data files. Returns (ok, rewritten_anything)."""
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


def do_detect(cfg, a, state, state_path, run_dir, only):
    """Run the analyses on the data files as they are now. Returns (ok, ran_anything)."""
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


def main():
    global LOG_FH
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", default="all", choices=tuple(ALL_STEPS),
                    help="all (default: download+prepare+detect) | download | prepare | detect | "
                         "push (send the downloaded logs with scp) | fetch (download + push)")
    ap.add_argument("--config", default=os.path.join(HERE, "pipeline.toml"))
    ap.add_argument("--dry-run", action="store_true", help="show what would happen, change nothing")
    ap.add_argument("--force", action="store_true",
                    help="prepare: rebuild every data file from scratch; detect: run even without new data; "
                         "push: send ALL local logs, not only the new ones")
    ap.add_argument("--only", default="",
                    help="comma-separated names: data files for 'prepare', analyses for 'detect'")
    ap.add_argument("--list", action="store_true", help="list the data files and analyses, with their last run")
    # older spellings, kept so existing commands keep working
    ap.add_argument("--sync-only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--no-sync", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.sync_only:
        a.step = "download"
    steps = ALL_STEPS[a.step]
    if a.no_sync and a.step == "all":
        steps = ("prepare", "detect")
    only = {x.strip() for x in a.only.split(",") if x.strip()}
    if only and a.step == "all":
        ap.error("--only needs a step: 'prepare --only …' (data files) or 'detect --only …' (analyses)")

    cfg = load_config(a.config)
    P = cfg["paths"]
    os.makedirs(P["state_dir"], exist_ok=True)
    state_path = os.path.join(P["state_dir"], "state.json")
    state = load_json(state_path, {})

    if a.list:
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
        return 0

    lock = open(os.path.join(P["state_dir"], "pipeline.lock"), "w")
    try:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except (BlockingIOError, OSError):
        print("another pipeline run is still going — try again when it has finished", flush=True)
        return 0 if a.step == "all" else 2        # the hourly timer just skips; a manual call is told

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = os.path.join(P["state_dir"], "logs", f"{stamp}_{a.step}")
    if not a.dry_run:
        os.makedirs(run_dir, exist_ok=True)
        LOG_FH = open(os.path.join(run_dir, "pipeline.log"), "a")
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
    if "prepare" in steps:
        res, rewrote = do_prepare(cfg, a, state, run_dir, only if a.step == "prepare" else set())
        ok &= res
        touched |= rewrote
        if not a.dry_run:
            atomic_json(state_path, state)
    if "detect" in steps:
        if a.step == "detect" and state.get("prepared_fp") and state.get("prepared_fp") != data_fingerprint(cfg)[0]:
            log("detect: note — newer logs were downloaded but not prepared yet; "
                "the analyses use the data files as they are (run 'prepare' first to include them)")
        res, ran = do_detect(cfg, a, state, state_path, run_dir, only if a.step == "detect" else set())
        ok &= res
        touched |= ran

    if touched and not a.dry_run:                  # tell the dashboard to reload
        pi = state.get("prepared_info") or {}
        atomic_json(os.path.join(P["project_root"], ".pipeline_stamp"),
                    {"updated": now_iso(), "data_until": pi.get("data_until") or state.get("last_download"),
                     "n_routers": pi.get("n_routers"), "n_log_files": pi.get("n_log_files")})
    if not a.dry_run:
        state["last_run"] = {"at": now_iso(), "step": a.step, "ok": ok, "log": run_dir}
        atomic_json(state_path, state)
    log(f"pipeline {a.step} end — {'OK' if ok else 'with errors'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())