"""Plain-language help shown on the pages (for first-time users) and the shared colour legend."""
import streamlit as st

HELP = {
    "oui_router": (
        "**What this page shows.** Traffic is grouped into *series* = one **router × device-maker (OUI) × "
        "direction**. Each series is cut into time **windows**, and two independent detectors score every window:\n\n"
        "- **KDE** — flags a window that looks **isolated / atypical** compared with the other windows of the same "
        "series (an unusual moment).\n"
        "- **KL** — flags a window where the behaviour **shifted and stayed different** from the rest of the series "
        "(a sustained change).\n"
        "- **KDE ∩ KL** — windows both detectors agree on (strongest signal).\n\n"
        "**How to read it.** Every method is included. On the full-resolution plot only **KDE ∩ KL** is switched "
        "on by default; click **KDE** / **KL** in the plot legend to show all the windows of that method (the "
        "shared ones included). **Red = flagged by both** (always on top), **violet = KDE**, **orange = KL**. Pick a window in "
        "*Inspect a window* to see it up close, and compare each method's score distribution at the bottom."
    ),
    "kl_flows": (
        "**What this page shows.** Whole **flows** whose overall behaviour differs most from the normal baseline, "
        "measured by **KL divergence** (a “how different is this distribution” score — higher = more different).\n\n"
        "**How to read it.** The table lists the flagged flows (most different first). Pick one and the app draws it "
        "(**red**) next to its **closest normal flows** (**blue**) — if the red curve looks clearly different from the "
        "blue ones, that's the anomaly."
    ),
    "kde_flows": (
        "**What this page shows.** Whole **flows** that look **unlike the bulk of normal traffic**, measured by a "
        "**density** score (KDE): normal traffic sits in crowded regions; unusual flows sit where few others do "
        "(higher “unusualness” = more alone).\n\n"
        "**How to read it.** Pick a flagged flow (**red**) and compare it with its nearest normal flows (**blue**)."
    ),
    "kl_split": (
        "**What this page shows.** The KL difference score `D_i`, computed **separately for each device maker "
        "(OUI)** and data **split** — a flow is compared only with "
        "flows of the same kind of device.\n\n"
        "**How to read it.** Same layout as the other flow pages: pick a possible anomaly (**red**) and it is drawn "
        "above the **normal flows of the same device maker and split** that came closest to the threshold "
        "(**blue**). Below, the distribution of `D_i` shows how far above the threshold it is."
    ),
    "kde_oui": (
        "**What this page shows.** The KDE density score, computed **separately for each device maker (OUI)** "
        "(and, in runs analysed by flow length, for each length group): a flow is flagged when it sits far from "
        "the other flows **of the same kind of device**.\n\n"
        "**How to read it.** Same layout as the other flow pages: pick a possible anomaly (**red**) and compare it "
        "with its nearest normal flows of the same device maker (**blue**)."
    ),
    "sliding": (
        "**What this page shows.** A **forecasting** detector: a time-series model predicts what each bin *should* be "
        "from its recent history, and a bin is flagged when the **actual** value is far from the **forecast** / "
        "outside its predicted range.\n\n"
        "**Context and horizon.** The model is shown the **context** = the last *C* bins of the past (grey band), "
        "and forecasts the **horizon** = the next *H* bins (amber band). Only horizon bins are compared with the "
        "forecast, so an anomaly can only be flagged inside a horizon.\n\n"
        "**Representations (windowing)** — how each series is cut for the model:\n"
        "- **causal (sliding)** — a context window slides along; the model forecasts a short horizon just after it, "
        "again and again. Best coverage of the series.\n"
        "- **chunks (no sliding)** — the series is cut into disjoint long windows; the tail of each is forecast from "
        "the rest.\n"
        "- **full (no sliding)** — one window per series: the whole series minus the last few bins is the context, and "
        "only those last bins are forecast.\n\n"
        "Pick the data too: **flow 1-min / 5-min** (per connection) or **oui×router** (aggregated).\n\n"
        "**Methods (m0–m5)** — six ways of deciding “too far” from the forecast:\n"
        "- **m0** — the actual value is **outside the prediction band**.\n"
        "- **m1** — the error is **unusually large vs its own history** (expanding z-score).\n"
        "- **m2** — the **normalized error** (error ÷ the series' value range) is too big.\n"
        "- **m3** — the error is **far above the typical error** so far (expanding MAE ratio).\n"
        "- **m4** — same idea on **percentage** error (expanding MAPE, with a floor for near-zero values).\n"
        "- **m5** — **m0 and m2** together (outside the band *and* a big normalized error).\n"
        "- **consensus** — a bin flagged only where **all** chosen methods agree (intersection).\n\n"
        "**Views.** *Whole series* = the full timeline with anomalies marked. *Windows* = zoom into one window: "
        "**blue** = actual over the **grey context** and the **amber horizon**, **red ○** = anomalies (horizon only)."
    ),
}


def page_help(key):
    md = HELP.get(key)
    if md:
        with st.expander("ℹ️ How to read this page", expanded=False):
            st.markdown(md)


def color_legend(kind="flows"):
    """One shared colour legend, shown the same way on every page so the colours always mean the
    same thing: red = possible anomaly, blue = normal / actual, orange = forecast."""
    if kind == "forecast":
        st.caption("🔵 **blue = actual (real series)**  ·  🔴 **red ○ = possible anomaly**")
    elif kind == "windows":
        st.caption("🟥 **red = KDE ∩ KL** (both detectors) · 🟪 **violet = KDE** (atypical moment) · "
                   "🟧 **orange = KL** (sustained change) · 🔵 blue = the series. On the plot only KDE ∩ KL is "
                   "on by default — click the others in the plot legend.")
    else:   # flows
        st.caption("🔴 **red = possible anomaly**  ·  🔵 **blue = normal flow** (reference for comparison)")


def flow_features_help():
    """Shared explainer for the per-flow channel plots (KL / KDE / split pages)."""
    with st.expander("What am I looking at?  (the flow feature channels)", expanded=False):
        st.markdown(
            "Each small plot is **one connection (flow) over time**; each column is one **feature channel**:\n"
            "- **packet_count** — packets per time bin (how busy the flow is).\n"
            "- **mean_packet_size** — average packet size in the bin, in bytes (small+frequent vs large+rare).\n"
            "- **mean_iat** — mean inter-arrival time between packets, in seconds (spacing / burstiness).\n"
            "- **std_packet_size** — how much the packet sizes vary inside the bin (0 = all packets the same size).\n"
            "- **fwd_… / bwd_…** — the same split by direction (forward = client→server, backward = server→client).\n\n"
            "Compare the **red** (possible-anomaly) flow against the **blue** normal flows next to it: a real "
            "anomaly looks different in shape or level from the normal ones.")


# what 'region_id' means on each flow page (shown under the table and as the column's tooltip)
REGION_HELP = {
    "kde": ("**region_id** — the group of similar possible anomalies this flow belongs to. The flows are "
            "flagged first (by their density score); only then are the flagged flows grouped by how alike "
            "they are. **0, 1, 2, …** = group number (just a label, not a ranking); **−1** = a possible "
            "anomaly that is not like enough to the others to form a group (a group needs at least 5 flows). "
            "The group does not decide whether a flow is flagged."),
    "kl": ("**region_id** — the group of similar flows this flow belongs to. Here the group IS what gets "
           "tested: a flow is a possible anomaly because its whole group differs from the normal traffic. "
           "The number is just a label (the order of the groups is given by region_rank)."),
}
