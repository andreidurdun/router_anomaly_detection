"""The automatic pipeline behind pipeline.py: download → push → prepare → detect.

    common.py    logging, JSON state files, the local log folders, running a script
    config.py    pipeline.toml / laptop.toml: defaults, {placeholders}, where each script is
    download.py  1. list the log server and download only the new / grown files
    push.py      send the downloaded logs to the analysis machine over ssh (laptop)
    prepare.py   2. rebuild the data parquets (only the routers that changed)
    detect.py    3. run the analyses that are due, keep the newest runs
    cli.py       the command line (steps, --only, --list, lock, dashboard stamp)

Only the standard library is imported at start-up, so download / push also run on a laptop
that has no analysis packages (pyarrow is needed by 'prepare' only).
"""
