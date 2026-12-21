#!/usr/bin/env python3
"""
keepalive.py — keeps the server from being stopped for inactivity.

Every hour it keeps ONE CPU core busy from hh:57 to hh:03 (6 minutes, across the hour change),
then sleeps until the next hh:57. It runs at the lowest priority (nice 19), so the dashboard and
any real job always win the CPU.

Start it once, in the background (survives closing the terminal):
    nohup python3 /mnt/anomaly_detection/src/keepalive.py > /mnt/anomaly_detection/keepalive.log 2>&1 &
Check it is running:
    pgrep -af keepalive.py ; tail /mnt/anomaly_detection/keepalive.log
Stop it:
    pkill -f keepalive.py

Options:
    --start 57 --end 3     minutes past the hour (default 57 -> 03)
    --test                 do one short cycle now (20 s busy) and exit, to check it works
"""
import argparse
import datetime as dt
import os
import sys
import time


def log(msg):
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def busy(seconds):
    """Spin one core for `seconds` (pure CPU work, no memory, no disk)."""
    end = time.monotonic() + seconds
    x = 0
    while time.monotonic() < end:
        for _ in range(200_000):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF
    return x


def next_start(now, start_min):
    t = now.replace(minute=start_min, second=0, microsecond=0)
    return t if t > now else t + dt.timedelta(hours=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, default=57, help="minute the busy period starts (default 57)")
    ap.add_argument("--end", type=int, default=3, help="minute it ends (default 3, i.e. in the next hour)")
    ap.add_argument("--test", action="store_true", help="one 20 s busy cycle now, then exit")
    a = ap.parse_args()
    try:
        os.nice(19)                       # lowest priority: never slows the dashboard down
    except OSError:
        pass
    if a.test:
        log("test: busy for 20 s"); busy(20); log("test: done — it works"); return
    dur_min = (a.end - a.start) % 60 or 60
    log(f"keepalive started: CPU busy every hour from :{a.start:02d} to :{a.end:02d} ({dur_min} min), pid {os.getpid()}")
    while True:
        now = dt.datetime.now()
        # started (or woke up) inside the window -> finish the remaining part of it now
        in_window = (now.minute - a.start) % 60 < dur_min
        if in_window:
            start = now.replace(second=0, microsecond=0) - dt.timedelta(minutes=(now.minute - a.start) % 60)
        else:
            start = next_start(now, a.start)
            wait = (start - now).total_seconds()
            log(f"sleeping until {start:%H:%M}")
            time.sleep(wait)
        end = start + dt.timedelta(minutes=dur_min)
        secs = (end - dt.datetime.now()).total_seconds()
        if secs > 0:
            log(f"busy until {end:%H:%M}")
            busy(secs)
            log("idle again")
        time.sleep(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)