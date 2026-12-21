"""pipeline.toml / laptop.toml: read, fill in the defaults, expand the {placeholders}."""
import os
import sys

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
