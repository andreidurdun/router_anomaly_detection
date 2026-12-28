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
  the logs over with ssh (set [push] target in that machine's config):
  python pipeline.py fetch  --config laptop.toml    # download + push (only the new files)
  python pipeline.py push   --config laptop.toml    # send every local log not sent yet (or grown)
  python pipeline.py push --force --config laptop.toml   # send every local log file again
  python pipeline.py push --mark-sent --config laptop.toml   # after copying the logs by hand (tar):
                                                              # record them as sent, send nothing
  With [push] exclude_ports set (e.g. [80, 443]), the copies sent leave out the connections on those
  ports (their new_conn, pkt and ech lines); the local logs stay complete.
  python pipeline.py --list               # data files + analyses, and when each was last built / run

  With [packets] store_dir set, 'prepare' first converts the closed log files (all but the newest of
  each router) into the packet store and builds the data files from it; the converted logs can then go:
  python pipeline.py delete-logs --dry-run   # list the converted log files that would be deleted
  python pipeline.py delete-logs             # delete them (the newest file of each router is kept)
"""
import argparse
import datetime as dt
import gzip
import hashlib
import html.parser
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import as_completed, ProcessPoolExecutor, ThreadPoolExecutor


# ==================================================================================================
# Small helpers shared by every step; the config (pipeline.toml / laptop.toml: read, fill in the defaults, expand the {placeholders})
# ==================================================================================================
LOG_FH = None          # set by main(): the run's pipeline.log (None = console only)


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


# ==================================================================================================
# pipeline.toml / laptop.toml: read, fill in the defaults, expand the {placeholders}
# ==================================================================================================
try:
    import tomllib
except ModuleNotFoundError:          # Python < 3.11
    import tomli as tomllib          # pip install tomli

# where a script named only by its file name (older configs: script = "anomaly_kl.py") is looked up
SCRIPT_FOLDERS = ("methods", "extractors", "tools")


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
    u.setdefault("exclude_ports", [])         # connections on these ports are left out of what is sent
    cfg.setdefault("data", {}).setdefault("exclude_ports", [])   # connections left out of the data files
    k = cfg.setdefault("packets", {})
    k.setdefault("store_dir", "")             # packet store (extractors/packet_store.py); empty = data from the logs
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


def script_path(cfg, script):
    """A project script named in the config, relative to src_dir ('methods/anomaly_kl.py').
    A bare file name from an older config ('anomaly_kl.py') is found in the src sub-folders."""
    src = cfg["paths"]["src_dir"]
    path = os.path.join(src, script)
    if os.path.exists(path) or os.path.dirname(script):
        return path
    for sub in SCRIPT_FOLDERS:
        cand = os.path.join(src, sub, script)
        if os.path.exists(cand):
            return cand
    return path


# ==================================================================================================
# 1. DOWNLOAD — list the log server (HTTP directory listing) and fetch only what is new; PUSH — send the downloaded logs to the analysis machine over ssh (laptop)
# ==================================================================================================
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,200}$")   # names coming from the server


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
    """Directory listings, size checks and downloads (python -m http.server, nginx autoindex, apache…)."""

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


def sync(cfg, dry_run=False, on_done=None):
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
        files = sorted((f for f in files if fpat.match(f)), key=file_order)
        if since_s is not None:                       # older files are already where they are needed
            files = [f for f in files if (file_time_s(f) or since_s) >= since_s]
        have = local_sizes(r)
        if open_prev is None:                        # first sync with this version: the last N files
            maybe_open = set(files[-int(s["recheck_last"]):]) if int(s["recheck_last"]) > 0 else set()
        else:
            maybe_open = set(open_prev.get(r, [])) | set(files[-1:])
        # every RECENT file may still be growing (uploads can finish after a newer file appears)
        maybe_open |= {f for f in files if (file_time_s(f) or 0) > now_s - complete_s}
        prev_r = set(files) if open_prev is None else set(open_prev.get(r, []))
        todo, still_open = [], []
        for f in files:
            url = base + urllib.parse.quote(r) + "/" + urllib.parse.quote(f)
            lp = os.path.join(logs_dir, r, f)
            if f not in have:
                todo.append((f, url, lp, "new"))
                ft = file_time_s(f)
                if f == files[-1] or (ft is not None and now_s - ft <= complete_s):
                    still_open.append(f)              # just downloaded and recent: may still grow
                continue
            if f not in maybe_open:
                continue
            ft = file_time_s(f)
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

    ex = ThreadPoolExecutor(max_workers=int(s["workers"]))
    try:
        futs = [ex.submit(get, t) for t in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                (r, f, *_), n = fu.result()
                changed.setdefault(r, []).append(f); total += n
                if on_done is not None:
                    on_done(r, f)
            except Exception as e:
                log(f"sync: download failed: {e}")
                errors.append("download")
            if i % 200 == 0:
                log(f"sync: {i}/{len(todo)} files ({time.time() - t2:.0f}s)")
    except KeyboardInterrupt:
        ex.shutdown(wait=False, cancel_futures=True)   # stop now: drop the files not started yet
        log(f"sync: stopped by Ctrl+C after {sum(len(v) for v in changed.values())} of {len(todo)} files "
            f"— run the same command again to continue")
        raise
    ex.shutdown()
    if not errors:
        atomic_json(open_path, open_now)
    log(f"sync: downloaded {sum(len(v) for v in changed.values())} files ({human(total)}) "
        f"for {len(changed)} routers in {time.time() - t2:.0f}s" + (f"; {len(errors)} errors" if errors else ""))
    return changed


def do_download(cfg, a, state):
    """The 'download' step. Returns ok."""
    if not cfg["server"]["url"]:
        log("download: skipped — no server.url in the config (logs arrive by copy)")
        return True
    try:
        changed = sync(cfg, dry_run=a.dry_run)
        if changed and not a.dry_run:
            state["last_download"] = now_iso()
        return True
    except KeyboardInterrupt:
        log("download: stopped (Ctrl+C) — the files downloaded so far are kept (and will be sent by 'push')")
        raise
    except Exception as e:
        log(f"download: FAILED: {e}")
        return False


# ==================================================================================================
# PUSH — send the downloaded logs to the analysis machine over ssh (run on the laptop)
# ==================================================================================================
def sent_path(cfg):
    return os.path.join(cfg["paths"]["state_dir"], "push_sent.json")


class PortFilter:
    """push.exclude_ports: the copy of each log that is sent leaves out the connections whose source or
    destination port is in the list (the same rule as --exclude-ports in the analyses): their new_conn
    line and every pkt / ech line of the same id. The local log files are never changed.

    Only new_conn lines carry the ports, and a connection goes on from one log file to the next, so the
    files of a router are filtered in order, carrying the ids of the excluded connections that are still
    open. A new_conn that reuses an id ends the previous connection with that id. pkt / ech lines whose
    new_conn is in no local file are kept (as the extractors, which then count them as orphans). Dropping
    whole connections does not move the other packets: a pkt time is relative to the previous packet of
    the SAME connection.

    Per router (state_dir/push_filter/<router>.json) it keeps:
      base, base_web   the excluded ids open at the start of a recent file, so the next push starts there
                       instead of re-reading the router's older logs;
      sent             name -> [local size, digest] of the filtered copies sent: when a file grows, the
                       later files are filtered again and the ones whose copy changed are sent again.
    Without a usable checkpoint (first push with the filter, --force, an old file that changed) the state
    is rebuilt from the logs of the LOOKBACK_S before the first file to send; ids with no activity for
    LOOKBACK_S are forgotten (a later packet of such an id is kept)."""
    LOOKBACK_S = 2 * 86400
    KEEP_FILES = 3                     # the checkpoint stays at least this many files before the newest

    def __init__(self, cfg):
        self.ports = sorted({int(p) for p in cfg["push"]["exclude_ports"]})
        self.pset = set(self.ports)
        self.dir = os.path.join(cfg["paths"]["state_dir"], "push_filter")
        self.logs_dir = cfg["paths"]["logs_dir"]
        self.open_s = max(6.0, 3 * float(cfg["server"].get("assume_complete_hours", 2))) * 3600
        self.cache, self.pending = {}, {}
        self.n_raw = self.n_out = 0

    def _path(self, r):
        return os.path.join(self.dir, r + ".json")

    def _load(self, r):
        if r not in self.cache:
            c = load_json(self._path(r), {})
            if c.get("ports") != self.ports:                  # first time, or other ports: start again
                c = {"ports": self.ports, "base": None, "base_web": {}, "sent": {}}
            self.cache[r] = c
        return self.cache[r]

    def _port(self, x):
        try:
            return int(x)
        except ValueError:
            return -1

    def filter_bytes(self, raw, web, t):
        """raw log bytes -> the bytes to send. web = {id: last activity (file time)} of the excluded
        connections still open; updated in place."""
        pset, keep = self.pset, []
        for line in raw.splitlines(keepends=True):
            if line.startswith(b"pkt,") or line.startswith(b"ech,"):
                j = line.find(b",", 4)
                lid = (line[4:j] if j >= 0 else line[4:]).rstrip(b"\r\n")
                if lid in web:
                    web[lid] = t
                    continue
            elif line.startswith(b"new_conn,"):
                p = line.rstrip(b"\r\n").split(b",")
                if len(p) >= 9:                               # a damaged line is kept (the extractors skip it)
                    if self._port(p[7]) in pset or self._port(p[8]) in pset:
                        web[p[1]] = t
                        continue
                    web.pop(p[1], None)                       # id reused by a connection that is kept
            keep.append(line)
        return b"".join(keep)

    def _prune(self, web, t):
        old = t - self.LOOKBACK_S
        for k in [k for k, v in web.items() if v < old]:
            del web[k]

    def stream(self, todo, have_all):
        """Yield (router, file, local size, filtered bytes) for every file to send: the files in todo
        ({router: [(file, size)]}) plus the later files whose filtered copy changed since it was sent."""
        for r, need_l in todo.items():
            need = {f for f, _ in need_l}
            names = sorted(have_all[r], key=file_order)
            c = self._load(r)
            first = min(names.index(f) for f in need)
            if c.get("base") in names and names.index(c["base"]) <= first:
                start = names.index(c["base"])
                web = {k.encode("latin-1"): v for k, v in c.get("base_web", {}).items()}
            else:                                             # rebuild the state from the recent logs
                t_first = file_time_s(names[first]) or 0
                start = next(i for i, f in enumerate(names) if (file_time_s(f) or 0) >= t_first - self.LOOKBACK_S
                             or i == first)
                web = {}
            now_s = time.time()
            recent = next((i for i, f in enumerate(names) if (file_time_s(f) or 0) >= now_s - self.open_s),
                          len(names))
            new_base = max(start, min(len(names) - self.KEEP_FILES, recent))
            next_prune = None
            for i in range(start, len(names)):
                f = names[i]
                t = file_time_s(f) or 0
                if next_prune is None or t >= next_prune:
                    self._prune(web, t); next_prune = t + 3600
                if i == new_base:
                    self._prune(web, t)
                    c["base"] = f
                    c["base_web"] = {k.decode("latin-1"): v for k, v in web.items()}
                try:
                    with open(os.path.join(self.logs_dir, r, f), "rb") as fh:
                        raw = fh.read()
                except OSError as e:
                    log(f"push: cannot read {r}/{f}: {e}")
                    continue
                out = self.filter_bytes(raw, web, t)
                if f not in need:
                    rec = c["sent"].get(f)
                    # before the first file to send: only read for the state; a file sent before the
                    # filter existed (or marked as sent) has no digest and is left as it is
                    if i < first or rec is None or rec[1] == hashlib.sha1(out).hexdigest()[:16]:
                        continue
                self.pending[f"{r}/{f}"] = (r, f, len(raw), hashlib.sha1(out).hexdigest()[:16])
                self.n_raw += len(raw); self.n_out += len(out)
                yield r, f, len(raw), out
            self._save(r)

    def confirm(self, name):
        """The remote side unpacked this file: remember the digest of the copy it got."""
        it = self.pending.pop(name, None)
        if it is not None:
            r, f, size, dig = it
            self._load(r)["sent"][f] = [size, dig]

    def _save(self, r):
        c = self.cache.get(r)
        if c is None:
            return
        t_base = file_time_s(c["base"] or "") or time.time()
        c["sent"] = {f: v for f, v in c["sent"].items() if (file_time_s(f) or 0) >= t_base - self.LOOKBACK_S}
        os.makedirs(self.dir, exist_ok=True)
        atomic_json(self._path(r), c)

    def save(self):
        for r in self.cache:
            self._save(r)


def do_push(cfg, a, state):
    """Send the local logs to the analysis machine over ssh (a gzip-compressed tar stream; scp is
    blocked on some Windows laptops). The laptop remembers what it sent (name +
    size, push_sent.json): every run sends each log that was never sent or has grown since — so nothing
    is missed whatever was interrupted (Ctrl+C, sleep, network). --force = send everything again;
    --mark-sent = record everything as sent without sending (after copying the logs another way)."""
    u, logs_dir = cfg["push"], cfg["paths"]["logs_dir"]
    if not u["target"] or ":" not in u["target"]:
        log("push: set push.target = \"user@host:/folder\" in the config"); return False
    host, rdir = u["target"].split(":", 1)
    rdir = rdir.rstrip("/") or "/"
    fpat = re.compile(cfg["server"]["file_pattern"])
    sent = {} if a.force else load_json(sent_path(cfg), {})
    todo, have_all = {}, {}
    for rd in router_dirs(cfg):
        r = os.path.basename(rd)
        with os.scandir(rd) as it:
            have = {e.name: e.stat().st_size for e in it if e.is_file() and fpat.match(e.name)}
        got = sent.get(r, {})
        fs = sorted((f for f, n in have.items() if got.get(f) != n), key=file_order)
        if fs:
            todo[r] = [(f, have[f]) for f in fs]
            have_all[r] = have
    n = sum(len(v) for v in todo.values())
    if a.mark_sent:
        for r, fs in todo.items():
            sent.setdefault(r, {}).update(dict(fs))
        atomic_json(sent_path(cfg), sent)
        log(f"push: recorded {n} files as already sent (nothing was copied)")
        return True
    if not n:
        log("push: nothing new to send"); return True
    filt = PortFilter(cfg) if u["exclude_ports"] else None
    log(f"push: {n} files of {len(todo)} routers -> {u['target']}" +
        (f"  (without the connections on port {', '.join(map(str, filt.ports))})" if filt else ""))
    if a.dry_run:
        return True
    opts = (["-o", "BatchMode=yes"] if u["batch_mode"] else []) + [str(o) for o in u["ssh_options"]]
    # full path, as the terminal finds it (on Windows, starting a bare name can fail: WinError 5)
    ssh = [shutil.which("ssh") or "ssh", "-p", str(u["port"])] + opts + [host]
    # everything in ONE compressed stream; the remote tar names each file it unpacks (-v), so what
    # arrived is recorded as it goes and an interrupted push resumes where it stopped
    untar = ssh[:-1] + ["-o", "ServerAliveInterval=60", "-o", "ServerAliveCountMax=5", host,
                        f"tar -xzvf - --no-same-owner -C {shlex.quote(rdir)}"]
    t0 = time.time()
    # router folders, one ssh call; the list goes through stdin (on the command line, hundreds of
    # folders exceed the Windows limit: WinError 206)
    dirs = "\0".join(f"{rdir}/{r}" for r in todo)
    r = subprocess.run(ssh + ["xargs -0 mkdir -p --"], input=dirs, capture_output=True, text=True,
                       timeout=300)
    if r.returncode != 0:
        log(f"push: FAILED to reach {host}: {(r.stderr or r.stdout).strip()[:300]}"); return False
    items = [(router, f, size) for router, files in todo.items() for f, size in files]
    by_name = {f"{router}/{f}": (router, f, size) for router, f, size in items}
    done, n_sent = [], [0]                     # names the remote tar reported / how many recorded

    def record(names):
        for name in names[n_sent[0]:]:
            if name in by_name:
                router, f, size = by_name[name]
                sent.setdefault(router, {})[f] = size
                if filt is not None:
                    filt.confirm(name)
        n_sent[0] = max(n_sent[0], len(names))

    if filt is None:
        stream = ((router, f, size, None) for router, f, size in items)
    else:
        def stream_filtered():
            for router, f, size, data in filt.stream(todo, have_all):
                by_name[f"{router}/{f}"] = (router, f, size)    # the size of the local file that was read
                yield router, f, size, data
        stream = stream_filtered()

    def progress(n_written):
        record(done[:-1])                      # the last name may still be unpacking
        atomic_json(sent_path(cfg), sent)
        log(f"push: {n_written}/{n} files compressed and sent, {n_sent[0]} confirmed "
            f"({time.time() - t0:.0f}s)")

    err = "interrupted"
    try:
        err = _send_tar(untar, logs_dir, stream, done, progress)
    finally:
        record(done if err is None else done[:-1])
        atomic_json(sent_path(cfg), sent)                  # what was sent stays recorded, even on Ctrl+C
        if filt is not None:
            filt.save()
    ok = err is None
    if filt is not None and filt.n_raw:
        log(f"push: port {', '.join(map(str, filt.ports))} left out: sent {human(filt.n_out)} of "
            f"{human(filt.n_raw)} ({100 * (1 - filt.n_out / filt.n_raw):.0f}% less)")
    if ok:
        state["last_push"] = now_iso()
    else:
        log(f"push: ssh transfer failed: {err[:300]}")
    log(f"push: sent {n_sent[0]} files in {time.time() - t0:.0f}s" +
        ("" if ok else " — the rest will be sent next time"))
    return ok


def _send_tar(untar, logs_dir, items, done, progress, every=2000):
    """Stream router/<file> for all items as one .tar.gz into 'ssh host tar -xzv' (file dates kept).
    items: (router, file, size, data); data = the bytes to send in place of the file (None = the file).
    The names the remote tar prints are appended to done; progress(n) is called every 'every' files.
    Returns None when the remote side unpacked everything, otherwise the error text."""
    with tempfile.TemporaryFile() as errf:        # a file, not a pipe: ssh can never block on it
        proc = subprocess.Popen(untar, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf)

        def read_names():
            for line in proc.stdout:
                done.append(line.decode("utf-8", "replace").rstrip("\r\n").removeprefix("./"))
        reader = threading.Thread(target=read_names, daemon=True); reader.start()
        problem = None
        try:
            with gzip.GzipFile(fileobj=proc.stdin, mode="wb", compresslevel=6, mtime=0) as gz, \
                    tarfile.open(fileobj=gz, mode="w|", format=tarfile.PAX_FORMAT) as tf:
                for i, (router, f, _n, data) in enumerate(items, 1):
                    path = os.path.join(logs_dir, router, f)
                    ti = tf.gettarinfo(path, arcname=f"{router}/{f}")
                    ti.uid = ti.gid = 0; ti.uname = ti.gname = ""; ti.mode = 0o644
                    if data is not None:
                        ti.size = len(data)
                        tf.addfile(ti, io.BytesIO(data))
                    else:
                        with open(path, "rb") as fh:
                            tf.addfile(ti, fh)
                    if i % every == 0:
                        progress(i)
        except OSError as e:                      # ssh ended early (it says why on stderr) or a local error
            problem = str(e)
        except BaseException:                     # Ctrl+C: stop ssh, keep what was confirmed
            proc.kill(); proc.wait(); reader.join(5)
            raise
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
        rc = proc.wait()
        reader.join()
        errf.seek(0)
        msg = errf.read().decode("utf-8", "replace").strip()
    if rc == 0 and problem is None:
        return None
    return msg or problem or f"ssh exit code {rc}"


# ==================================================================================================
# 2. PREPARE — rebuild the data parquets: incremental per-router extraction + derived files
# ==================================================================================================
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


def _extract_router(kind, script, rdir, out_path, bin_s, store_router="", exclude_ports=()):
    """Worker: one router -> one parquet part with the project's own extractor code (from the router's
    logs, or from its packet store when store_router is given), without the connections on exclude_ports."""
    kw = {"exclude_ports": list(exclude_ports)} if exclude_ports else {}
    import sys
    if os.path.dirname(script) not in sys.path:        # process_store imports packet_store next to it
        sys.path.insert(0, os.path.dirname(script))
    mod = _load_module(script, f"_extractor_{kind}")
    name = os.path.basename(rdir.rstrip("/"))
    tmp = out_path + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    if kind == "flows" and store_router:
        res = mod.process_store(store_router, name[:12], tmp, router_name=name, bin_s=bin_s, **kw)
    elif kind == "oui_series" and store_router:
        res = mod.process_store(store_router, name[:12], tmp, bin_s, **kw)
    elif kind == "flows":        # new_data_feature_extractor.process_router(dir, id, out, router_name, bin_s)
        res = mod.process_router(rdir, name[:12], tmp, router_name=name, bin_s=bin_s, **kw)
    elif kind == "oui_series":  # oui_series_extractor.process_router(dir, name, out, bin_s)
        res = mod.process_router(rdir, name[:12], tmp, bin_s, **kw)
    else:
        raise ValueError(f"unknown extract kind {kind}")
    if os.path.exists(tmp):
        os.replace(tmp, out_path)
        return True, res
    if os.path.exists(out_path):
        os.remove(out_path)                  # this router has no rows now
    return False, res


def data_ports(cfg):
    """[data] exclude_ports: the ports whose connections are left out of the data files (sorted)."""
    return sorted({int(p) for p in cfg["data"]["exclude_ports"]})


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
    excl = data_ports(cfg)
    code_sig = f"{os.path.getmtime(script)}:{bin_s}" + (":store" if sdir else "")   # re-extract all if the extractor changed
    if excl:                                          # ... or the ports left out
        code_sig += ":no" + "-".join(map(str, excl))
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
                          os.path.join(sdir, r) if sdir else "", excl):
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
        for p in parts:                      # row group by row group: a big router never sits whole in memory
            pf = pq.ParquetFile(p)
            for i in range(pf.num_row_groups):
                t = pf.read_row_group(i)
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
        log(f"prepare: packets: checking {len(rdirs)} routers for closed log files not converted yet "
            f"({cfg['general']['workers']} in parallel)")
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                r = fu.result()
                for k in tot:
                    tot[k] += r[k]
                if r["files"]:
                    log(f"prepare: packets: {i}/{len(futs)} routers ({time.time() - t0:.0f}s) — {r['router']}: "
                        f"{r['files']:,} log files, {r['packets']:,} packets, {r['conns']:,} connections"
                        + (f", {r['bad']:,} bad lines" if r["bad"] else "")
                        + (f", {r['orphan']:,} orphan packets" if r["orphan"] else ""))
            except Exception as e:
                ok = False
                log(f"prepare: packets: {i}/{len(futs)} routers — router {os.path.basename(futs[fu])} failed: {e}")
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
        if data_ports(cfg):                  # other ports left out = other data for the analyses
            state["prepared_fp"] += ":no" + "-".join(map(str, data_ports(cfg)))
        state["prepared_at"] = now_iso()
        state["prepared_info"] = {"n_log_files": n_files, "n_routers": len(router_dirs(cfg)),
                                  "data_until": state.get("last_download")}
    return ok, any(rewritten.values())


# ==================================================================================================
# 3. DETECT — run the analyses that are due, keep the newest runs
# ==================================================================================================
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


# ==================================================================================================
# The command line (steps, --only, --list, lock, dashboard stamp)
# ==================================================================================================
try:
    import fcntl                      # Linux / macOS
except ImportError:                   # Windows (download + push on a laptop)
    fcntl = None
    import msvcrt


# the default config: pipeline.toml next to pipeline.py
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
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
    global LOG_FH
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


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
