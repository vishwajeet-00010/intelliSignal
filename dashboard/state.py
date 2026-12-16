"""Shared Streamlit state and workload resolution across dashboard pages."""

from __future__ import annotations

from typing import Any, Dict, Optional

import streamlit as st

from simulation.engine import OPERATING_PROFILE

#: Every key the dashboard uses, with the value it starts at.
DEFAULTS: Dict[str, Any] = {
    "page": "Control room",
    # the traffic
    "traffic_kind": "preset",
    "custom_method": "manual",
    "preset": "typical",
    "duration_s": 900.0,
    "seed": 6101,
    "custom_workload": None,           # the resolved workload, as a dict
    "custom_spec": None,               # the form's own state, as a dict
    "custom_issues": [],               # what the resolver said about it
    "custom_form_revision": 0,         # fresh widget keys on generate/clear
    "custom_regen_token": 0,           # bumped to redraw the generated values
    "counted_csv": "",                 # a traffic count, as uploaded
    "counted_seed": 1,                 # which reading of those counts
    # the controller
    "controller": "dqn",
    "plan_ns": None,                   # None = use the configured plan
    "plan_ew": None,
    "compare_with": ["fixed_time", "actuated"],
    # what is running or has run
    "job_key": "",
    "compare_job_key": "",
    "hybrid_workload_id": "",
    "last_error": "",
    "profile": OPERATING_PROFILE,
}


# Keep settings even while their widgets are hidden.
PAGE_ONLY = ("duration_s", "seed", "counted_seed", "custom_method", "preset")


def init() -> None:
    """Fill in anything missing. Safe to call on every rerun."""
    if st.session_state.get("traffic_kind") == "counted":
        st.session_state.update(traffic_kind="custom", custom_method="csv")
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = (list(value) if isinstance(value, list)
                                     else value)
    # Touching a key marks it as still wanted, so Streamlit does not drop
    # it when the page that owns its widget is not being drawn.
    for key in PAGE_ONLY:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def get(key: str, default: Any = None) -> Any:
    return st.session_state.get(key, DEFAULTS.get(key, default))


def put(key: str, value: Any) -> None:
    st.session_state[key] = value


def reset_traffic() -> None:
    """Forget everything that belonged to the previous traffic.

    A run is only ever shown next to the traffic it was measured on, so
    changing the traffic must clear the jobs as well as the workload.
    """
    for key in ("job_key", "compare_job_key", "hybrid_workload_id",
                "last_error"):
        st.session_state[key] = DEFAULTS[key]


def using_counts() -> bool:
    return get("traffic_kind") == "custom" and get("custom_method") == "csv"


def current_workload():
    """The traffic the whole dashboard is working on right now.

    One function, used by every page, so two pages can never disagree
    about what is on the road.
    """
    from custom_traffic.workload import ResolvedWorkload
    from simulation.engine import preset_workload

    if using_counts():
        from custom_traffic.counts import (CountFileError, read_counts,
                                           to_workload)
        text = get("counted_csv") or ""
        if not text.strip():
            return None
        try:
            return to_workload(read_counts(text), name="counted",
                               seed=int(get("counted_seed") or 1))
        except (CountFileError, ValueError, KeyError):
            return None
    if get("traffic_kind") == "custom":
        data = get("custom_workload")
        if not data:
            return None
        try:
            return ResolvedWorkload.from_dict(data)
        except (KeyError, TypeError, ValueError):
            return None
    return preset_workload(get("preset"), float(get("duration_s")))


def set_custom_workload(workload) -> None:
    put("custom_workload", workload.to_dict() if workload is not None else None)
    reset_traffic()


def traffic_label() -> str:
    """How the current traffic is named on screen."""
    from simulation.engine import PRESETS

    if using_counts():
        return ("Counted traffic" if (get("counted_csv") or "").strip()
                else "Counted traffic (no file yet)")
    if get("traffic_kind") == "custom":
        data = get("custom_workload")
        return "Custom traffic" if data else "Custom traffic (not defined yet)"
    preset = PRESETS.get(get("preset"))
    return preset.label if preset else str(get("preset"))


def plan_override() -> Optional[Dict[str, float]]:
    """The fixed plan the user chose, or None to use the configured one."""
    ns, ew = get("plan_ns"), get("plan_ew")
    if ns is None or ew is None:
        return None
    return {"ns": float(ns), "ew": float(ew), "source": "chosen here"}
