"""PUSH — send the downloaded logs to the analysis machine over ssh (run on the laptop)."""
import gzip
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time

from .common import atomic_json, file_order, load_json, log, now_iso, router_dirs


def sent_path(cfg):
    return os.path.join(cfg["paths"]["state_dir"], "push_sent.json")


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
    todo = {}
    for rd in router_dirs(cfg):
        r = os.path.basename(rd)
        with os.scandir(rd) as it:
            have = {e.name: e.stat().st_size for e in it if e.is_file() and fpat.match(e.name)}
        got = sent.get(r, {})
        fs = sorted((f for f, n in have.items() if got.get(f) != n), key=file_order)
        if fs:
            todo[r] = [(f, have[f]) for f in fs]
    n = sum(len(v) for v in todo.values())
    if a.mark_sent:
        for r, fs in todo.items():
            sent.setdefault(r, {}).update(dict(fs))
        atomic_json(sent_path(cfg), sent)
        log(f"push: recorded {n} files as already sent (nothing was copied)")
        return True
    if not n:
        log("push: nothing new to send"); return True
    log(f"push: {n} files of {len(todo)} routers -> {u['target']}")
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
        n_sent[0] = max(n_sent[0], len(names))

    def progress(n_written):
        record(done[:-1])                      # the last name may still be unpacking
        atomic_json(sent_path(cfg), sent)
        log(f"push: {n_written}/{n} files compressed and sent, {n_sent[0]} confirmed "
            f"({time.time() - t0:.0f}s)")

    err = "interrupted"
    try:
        err = _send_tar(untar, logs_dir, items, done, progress)
    finally:
        record(done if err is None else done[:-1])
        atomic_json(sent_path(cfg), sent)                  # what was sent stays recorded, even on Ctrl+C
    ok = err is None
    if ok:
        state["last_push"] = now_iso()
    else:
        log(f"push: ssh transfer failed: {err[:300]}")
    log(f"push: sent {n_sent[0]} files in {time.time() - t0:.0f}s" +
        ("" if ok else " — the rest will be sent next time"))
    return ok


def _send_tar(untar, logs_dir, items, done, progress, every=2000):
    """Stream router/<file> for all items as one .tar.gz into 'ssh host tar -xzv' (file dates kept).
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
                for i, (router, f, _n) in enumerate(items, 1):
                    path = os.path.join(logs_dir, router, f)
                    ti = tf.gettarinfo(path, arcname=f"{router}/{f}")
                    ti.uid = ti.gid = 0; ti.uname = ti.gname = ""; ti.mode = 0o644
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
