"""Turn a plan's findings into concrete 'what to change' advice.

The rule engine records, for every breach, the numbers it compared (in
`evidence`). Advice re-reads those numbers and says, in plain English, the one
action that would clear the rule - so a FAIL is never just a red flag.
"""
from __future__ import annotations


def _gap(evidence: dict, key="actual", limit_key="limit") -> int | None:
    """numeric shortfall, e.g. aerobic 90 vs 150 -> 60."""
    actual, limit = evidence.get(key), evidence.get(limit_key)
    if isinstance(actual, (int, float)) and isinstance(limit, (int, float)):
        return int(limit - actual)
    return None


def _fix(rule_id: str, ev: dict, profile: dict | None) -> str | None:
    actual = ev.get("actual")
    limit = ev.get("limit")
    exercise = ev.get("exercise")
    day = ev.get("day")
    muscle = ev.get("muscle")

    if rule_id in ("R01", "R02"):           # weekly set ceiling
        if isinstance(actual, int) and isinstance(limit, int):
            return (f"Cut {muscle} from {actual} to {limit} sets this week "
                    f"(drop {actual - limit} sets across its sessions).")
        return f"Reduce the weekly sets for {muscle} to {limit}."

    if rule_id == "R03":
        return f"Train resistance on at least {limit} days a week."

    if rule_id == "R04":                    # aerobic minimum
        gap = _gap(ev)
        if gap is not None:
            days = (profile or {}).get("days_per_week") or 3
            per_day = max(5, gap // days)
            return (f"Add {gap} more minutes of aerobic work this week "
                    f"(you have {actual}, the minimum is {limit}): about {per_day} min "
                    f"per session.")
        return f"Add more aerobic work to reach {limit} minutes a week."

    if rule_id == "R06":
        return "Add balance exercises on at least 3 days this week."

    if rule_id in ("R07", "R09", "R09b"):
        return (f"Replace {exercise or 'this movement'} with a low-impact "
                f"alternative that does not load the affected joint.")

    if rule_id == "R08":
        return (f"Keep effort at or below RPE {limit} for {exercise or 'heavy lifts'} "
                f"given the cardiovascular condition.")

    if rule_id == "R10":
        return (f"Replace {exercise or 'this exercise'} with one that uses only "
                f"equipment the client owns.")

    if rule_id == "R11":
        return "Leave at least one full rest day in the week."

    if rule_id == "R12":                    # session over the window
        if isinstance(actual, int) and isinstance(limit, int):
            return (f"On {day}, shorten the session by {actual - limit} minutes "
                    f"(it is {actual} against a {limit}-minute window): drop or "
                    f"shorten one exercise.")
        return f"Shorten the {day} session to fit the {limit}-minute window."

    if rule_id in ("R13", "R13b"):          # rep range
        return f"Change {exercise} from {actual} to {limit} reps."

    if rule_id == "R14":                    # coverage
        return f"Add at least one exercise that trains {muscle}."

    if rule_id == "R16":
        return f"Give the {day} session a warm-up of at least {limit} minutes."

    if rule_id == "R17":
        return f"End the {day} session with a {limit}-minute cool-down."

    if rule_id == "R18":
        return f"Raise the rest on {exercise} to at least {limit}s (now {actual}s)."

    if rule_id == "R19":
        return "Put multijoint lifts before single-joint lifts within each session."

    if rule_id == "R20":
        return (f"Grow {muscle or 'weekly volume'} by at most 20% week over week "
                f"(it rose {actual}).")

    if rule_id == "R21":
        return (f"Make total weekly volume rise by at least 3% across the block "
                f"(it is {actual}).")

    if rule_id == "R00":
        return f"Use exact exercise names from the allowed list instead of {exercise or 'this one'}."

    return None


def advice(violations: list[dict], profile: dict | None = None) -> list[str]:
    """Ranked, deduplicated, actionable fixes for a plan's findings."""
    order = {"safety": 0, "guideline": 1, "note": 2}
    unique: dict[str, tuple[int, str]] = {}
    for v in sorted(violations, key=lambda x: order.get(x["severity"], 3)):
        text = _fix(v["rule_id"], v.get("evidence") or {}, profile)
        if not text:
            continue
        key = (v["rule_id"], text)
        unique.setdefault(key, (order.get(v["severity"], 3), text))
    ranked = [text for _, text in sorted(unique.values())]
    return ranked[:8]
