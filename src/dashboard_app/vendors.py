"""OUI -> vendor (device maker) name.
  1. overrides CSV (columns: oui, vendor) — for local names / corrections; path in $OUI_VENDOR_CSV,
     default <project>/data/oui_vendors.csv (optional)
  2. the IEEE registry bundled with the `netaddr` package (offline, no network needed)
  3. locally-administered MACs -> "randomized MAC"; anything else -> "unknown vendor"
"""
import functools
import os
import re

import pandas as pd
import streamlit as st

from .data import map_unique
from .settings import OUI_VENDOR_CSV

try:
    from netaddr import OUI as _NetaddrOUI
    HAVE_NETADDR = True
except Exception:          # netaddr not installed -> overrides CSV + randomized detection only
    _NetaddrOUI = None
    HAVE_NETADDR = False
_VENDOR_SUFFIXES = re.compile(
    r"[,.]?\s+(inc|inc\.|incorporated|corp|corp\.|corporation|co\.?,? ?ltd\.?|co\.|ltd\.?|limited|llc|"
    r"gmbh|s\.?a\.?|s\.?p\.?a\.?|b\.?v\.?|ag|plc|technology|technologies|electronics|international)\.?$",
    re.IGNORECASE)


def _norm_oui(o):
    """'B8:27:EB', 'b8-27-eb', 'b827eb', 'b8:27:eb:12:34:56' -> 'B827EB' (first 3 bytes), else ''."""
    s = re.sub(r"[^0-9A-Fa-f]", "", str(o or ""))
    return s[:6].upper() if len(s) >= 6 else ""


@st.cache_data(show_spinner=False)
def _vendor_overrides(path):
    if not path or not os.path.exists(path):
        return {}
    try:
        d = pd.read_csv(path, dtype=str)
        oc = next((c for c in d.columns if c.lower() in ("oui", "prefix", "mac_prefix", "assignment")), d.columns[0])
        vc = next((c for c in d.columns if c.lower() in ("vendor", "name", "organization", "org",
                                                          "organization name", "manufacturer")), d.columns[-1])
        return {_norm_oui(o): str(v).strip() for o, v in zip(d[oc], d[vc]) if _norm_oui(o) and str(v).strip()}
    except Exception:
        return {}


def _short_vendor(name, maxlen=28):
    """Trim legal suffixes so labels stay short: 'Raspberry Pi Foundation' stays, 'Google, Inc.' -> 'Google'."""
    n = str(name).strip()
    for _ in range(3):
        n2 = _VENDOR_SUFFIXES.sub("", n).strip(" ,.")
        if n2 == n:
            break
        n = n2
    return n if len(n) <= maxlen else n[:maxlen - 1] + "…"


@functools.lru_cache(maxsize=200_000)
def oui_vendor(oui, short=True):
    """Vendor (manufacturer) name for an OUI / MAC prefix. Never raises."""
    key = _norm_oui(oui)
    if not key:
        return ""
    ov = _vendor_overrides(OUI_VENDOR_CSV)
    if key in ov:
        return ov[key]
    if int(key[:2], 16) & 0b10:          # locally-administered bit -> randomized / private MAC
        return "randomized MAC"
    if HAVE_NETADDR:
        try:
            org = _NetaddrOUI(key).registration().org
            return _short_vendor(org) if short else str(org)
        except Exception:
            pass
    return "unknown vendor"


def oui_label(oui):
    """'b8:27:eb · Raspberry Pi Foundation' (or just the OUI if no vendor can be derived)."""
    v = oui_vendor(oui)
    return f"{oui} · {v}" if v else str(oui)


def oui_in_name(name):
    """The OUI token of a series name like '22101113e3ce_b8:27:eb_in' (oui-router forecast series), else ''.
    Only a token of exactly 3 bytes counts, so router ids / flow ids never match."""
    for tok in str(name).split("_"):
        if len(re.sub(r"[^0-9A-Fa-f]", "", tok)) == 6 and re.fullmatch(r"[0-9A-Fa-f:.\-]+", tok):
            return tok
    return ""


def add_vendor_col(df, oui_col="oui", name="vendor"):
    """Insert a vendor column right after the OUI column (no-op if there is no OUI column)."""
    if df is None or oui_col not in getattr(df, "columns", []):
        return df
    df = df.copy()
    if name in df.columns:
        df = df.drop(columns=[name])
    df.insert(list(df.columns).index(oui_col) + 1, name, map_unique(df[oui_col], oui_vendor))
    return df

