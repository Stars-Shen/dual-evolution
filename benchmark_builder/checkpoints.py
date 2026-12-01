"""Assign valid evaluation cuts from the planted stages and the original session dates."""
from copy import deepcopy
from datetime import date as calendar_date
from common import sessions, date, turns


def align(s, typ, d):
    if not isinstance(d, dict) or not isinstance(d.get("questions"), list):
        return d
    out = deepcopy(d)
    qs = out["questions"]
    ss = sessions(s)
    idx = turns(s)
    stages = out.get("stages") or []
    if not all(isinstance(g, dict) and g.get("after") in idx for g in stages):
        return out
    ns = [idx[g["after"]][0] for g in stages]
    if typ == "gradual_drift" and len(ns) == 3 and ns == sorted(set(ns)) and len(qs) in (2, 3):
        if len(qs) == 3:
            out["questions"] = qs = [qs[0], qs[-1]]
        qs[0]["session"] = ns[0]
        qs[-1]["session"] = max(
            ns[2], qs[-1].get("session") if qs[-1].get("session") in ss else ns[2]
        )
    if typ == "causal_shift" and len(ns) == 1 and len(qs) == 2:
        for q in qs:
            if q.get("session") not in ss or q["session"] < ns[0]:
                q["session"] = ns[0]
    if (
        typ == "emotional_noise"
        and len(ns) == 1
        and len(qs) == 1
        and ns[0] < ss[-1]
        and qs[0].get("session") not in (ns[0] + 1, ns[0] + 2)
    ):
        qs[0]["session"] = ns[0] + 1
    if typ == "bounded_temporary" and len(qs) == 2 and len(ns) == 1:
        try:
            a, b = [calendar_date.fromisoformat(out[k]) for k in ("window_start", "window_end")]
        except (KeyError, ValueError, TypeError):
            return out
        for q, opts in zip(
            qs,
            (
                [n for n in ss if n >= ns[0] and a <= date(s, n) <= b],
                [n for n in ss if date(s, n) > b and n >= ns[0]],
            ),
        ):
            if opts and q.get("session") not in opts:
                q["session"] = opts[0]
    if (
        typ == "implicit_ripple"
        and len(qs) == 1
        and out.get("trigger_ids")
        and all(k in idx for k in out["trigger_ids"])
    ):
        cut = max(idx[k][0] for k in out["trigger_ids"])
        if qs[0].get("session") not in ss or qs[0]["session"] < cut:
            qs[0]["session"] = cut
    return out
