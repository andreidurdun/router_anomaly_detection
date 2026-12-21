"""1. DOWNLOAD — list the log server (HTTP directory listing) and fetch only what is new."""
import datetime as dt
import html.parser
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from .common import atomic_json, file_order, file_time_s, human, load_json, log, now_iso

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
