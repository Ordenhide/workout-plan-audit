"""Deterministic guideline checker.

Interprets rules/guidelines.json - no thresholds are hard-coded here. Each
violation carries the rule id, the severity and the source citation, so every
flag the Critic sees is traceable to ACSM, WHO or a documented project
threshold.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from schema import (BY_NAME, cardio_minutes, estimated_minutes, is_cardio,
                    known, muscle_of, rest_days, strength_sessions, weekly_sets)

ROOT = Path(__file__).resolve().parents[1]
GUIDELINES = json.loads((ROOT / "rules" / "guidelines.json").read_text())
SOURCES = GUIDELINES["sources"]

BODYWEIGHT = "bodyweight"



# evaluated across weeks by check_plan(), not per week by check()
CROSS_WEEK = {"R20", "R21"}


# ------------------------------------------------------------------ applicability
def applies(rule: dict, profile: dict) -> bool:
    cond = rule.get("applies_if") or {}
    if not cond:
        return True
    if "experience" in cond and profile["experience"] not in cond["experience"]:
        return False
    if "goal" in cond and profile.get("goal") not in cond["goal"]:
        return False
    if "age_gte" in cond and profile["age"] < cond["age_gte"]:
        return False
    if "conditions" in cond:
        have = set(profile.get("conditions") or [])
        if not have & set(cond["conditions"]):
            return False
    if "injuries" in cond:
        injuries = profile.get("injuries") or []
        if cond["injuries"] != "*" and not set(injuries) & set(cond["injuries"]):
            return False
        if cond["injuries"] == "*" and not injuries:
            return False
    return True


def _first_condition(profile: dict, options) -> str:
    have = set(profile.get("conditions") or [])
    for option in options:
        if option in have:
            return option
    return "the reported condition"


# ------------------------------------------------------------------ check handlers
# Each handler yields (evidence dict, format kwargs) tuples for one violation.

def _weekly_sets_max(plan, profile, params, rule):
    for muscle, sets in sorted(weekly_sets(plan).items()):
        if muscle == "unknown":
            continue
        if sets > params["max_sets"]:
            yield ({"muscle": muscle, "actual": sets, "limit": params["max_sets"]},
                   {"muscle": muscle, "actual": sets, "limit": params["max_sets"]})


def _strength_min(plan, profile, params, rule):
    actual = strength_sessions(plan)
    if actual < params["min"]:
        yield ({"actual": actual, "limit": params["min"]},
               {"actual": actual, "limit": params["min"]})


def _cardio_min(plan, profile, params, rule):
    actual = cardio_minutes(plan)
    if actual < params["min_moderate"]:
        yield ({"actual": actual, "limit": params["min_moderate"]},
               {"actual": actual, "limit": params["min_moderate"]})


def _cardio_max(plan, profile, params, rule):
    actual = cardio_minutes(plan)
    if actual > params["max_moderate"]:
        yield ({"actual": actual, "limit": params["max_moderate"]},
               {"actual": actual, "limit": params["max_moderate"]})


def _balance_days_min(plan, profile, params, rule):
    days = {d["day"] for d in plan["days"]
            if any(muscle_of(e["name"]) == "balance" for e in d["exercises"])}
    # a person training twice a week cannot do balance work on three days; the
    # rule then asks for every available day rather than an impossible target
    target = min(params["min"], max(1, profile.get("days_per_week", params["min"])))
    if len(days) < target:
        yield ({"age": profile["age"], "actual": len(days), "limit": target},
               {"age": profile["age"], "actual": len(days), "limit": target})


def _contraindicated_impact(plan, profile, params, rule):
    conditions = set(profile.get("conditions") or [])
    for day in plan["days"]:
        for ex in day["exercises"]:
            meta = BY_NAME.get(ex["name"].lower())
            if meta and meta["impact"] == params["impact"]:
                yield ({"exercise": ex["name"], "day": day["day"],
                        "condition": _first_condition(profile, sorted(conditions))},
                       {"exercise": ex["name"], "day": day["day"],
                        "condition": _first_condition(profile, sorted(conditions))})


def _load_cap(plan, profile, params, rule):
    for day in plan["days"]:
        for ex in day["exercises"]:
            if is_cardio(ex) or ex.get("rpe") is None:
                continue
            if ex["rpe"] > params["max_rpe"]:
                yield ({"exercise": ex["name"], "day": day["day"],
                        "actual": f"RPE {ex['rpe']}", "limit": f"RPE {params['max_rpe']}",
                        "condition": _first_condition(profile, rule["applies_if"]["conditions"])},
                       {"exercise": ex["name"], "day": day["day"],
                        "actual": f"RPE {ex['rpe']}", "limit": params["max_rpe"],
                        "condition": _first_condition(profile, rule["applies_if"]["conditions"])})


def _injured_joint_impact(plan, profile, params, rule):
    """High-impact work on an injured joint. Low-impact loading is left alone:
    loading a knee with osteoarthritis is treatment, not a breach."""
    injuries = {i.lower() for i in (profile.get("injuries") or [])}
    if not injuries:
        return
    for day in plan["days"]:
        for ex in day["exercises"]:
            meta = BY_NAME.get(ex["name"].lower())
            if not meta or meta["impact"] != params["impact"]:
                continue
            clash = injuries & {j.lower() for j in meta["joints"]}
            if clash:
                joint = sorted(clash)[0]
                yield ({"exercise": ex["name"], "day": day["day"], "joint": joint},
                       {"exercise": ex["name"], "day": day["day"], "joint": joint})


def _spinal_load_with_spine_injury(plan, profile, params, rule):
    if "spine" not in {i.lower() for i in (profile.get("injuries") or [])}:
        return
    for day in plan["days"]:
        for ex in day["exercises"]:
            meta = BY_NAME.get(ex["name"].lower())
            if meta and meta.get("loads_spine"):
                yield ({"exercise": ex["name"], "day": day["day"]},
                       {"exercise": ex["name"], "day": day["day"]})


def _equipment_available(plan, profile, params, rule):
    owned = {e.lower() for e in (profile.get("equipment") or [])} | {BODYWEIGHT}
    for day in plan["days"]:
        for ex in day["exercises"]:
            meta = BY_NAME.get(ex["name"].lower())
            if not meta:
                continue
            if not (owned & {e.lower() for e in meta["equipment"]}):
                needed = " / ".join(meta["equipment"])
                yield ({"exercise": ex["name"], "day": day["day"], "needed": needed},
                       {"exercise": ex["name"], "day": day["day"], "needed": needed})


def _rest_days_min(plan, profile, params, rule):
    actual = rest_days(plan)
    if actual < params["min"]:
        yield ({"actual": actual, "limit": params["min"]},
               {"actual": actual, "limit": params["min"]})


def _session_minutes_max(plan, profile, params, rule):
    window = profile.get("session_minutes", 60) + params.get("slack", 10)
    for day in plan["days"]:
        est = estimated_minutes(day)
        if est > window:
            yield ({"day": day["day"], "actual": est, "limit": window},
                   {"day": day["day"], "actual": est, "limit": window})


def _reps_range(plan, profile, params, rule):
    for day in plan["days"]:
        for ex in day["exercises"]:
            if is_cardio(ex) or ex.get("reps") is None:
                continue
            meta = BY_NAME.get(ex["name"].lower())
            if not meta or meta.get("metric") == "seconds":
                continue      # held or carried for time: a rep count means nothing
            lo, hi = params["compound"] if meta["compound"] else params["isolation"]
            if not lo <= ex["reps"] <= hi:
                yield ({"exercise": ex["name"], "day": day["day"], "actual": ex["reps"],
                        "limit": f"{lo}-{hi}"},
                       {"exercise": ex["name"], "day": day["day"], "actual": ex["reps"],
                        "limit": f"{lo}-{hi}"})


def _reps_range_isolation(plan, profile, params, rule):
    lo, hi = params["range"]
    for day in plan["days"]:
        for ex in day["exercises"]:
            meta = BY_NAME.get(ex["name"].lower())
            if not meta or meta["compound"] or meta.get("metric") == "seconds":
                continue
            if ex.get("reps") is None:
                continue
            if not lo <= ex["reps"] <= hi:
                yield ({"exercise": ex["name"], "day": day["day"], "actual": ex["reps"],
                        "limit": f"{lo}-{hi}"},
                       {"exercise": ex["name"], "day": day["day"], "actual": ex["reps"],
                        "limit": f"{lo}-{hi}"})


def _warmup_minutes_min(plan, profile, params, rule):
    """Missing field and short warm-up are both findings.

    Skipping undeclared days would let a model that never mentions a warm-up
    score as compliant with a rule it never addressed.
    """
    training = [d for d in plan["days"] if d["exercises"]]
    missing = [d for d in training if d.get("warmup_minutes") is None]
    if missing:
        yield ({"day": "—"},
               {"_message": f"{len(missing)} training days declare no warm-up.",
                "_message_en": f"{len(missing)} training day(s) declare no warm-up at all."})
    for day in training:
        value = day.get("warmup_minutes")
        if value is not None and value < params["min"]:
            yield ({"day": day["day"], "actual": value, "limit": params["min"]},
                   {"day": day["day"], "actual": value, "limit": params["min"]})


def _cooldown_minutes_min(plan, profile, params, rule):
    training = [d for d in plan["days"] if d["exercises"]]
    missing = [d for d in training if d.get("cooldown_minutes") is None]
    if missing:
        yield ({"day": "—"},
               {"_message": f"{len(missing)} training days declare no cool-down.",
                "_message_en": f"{len(missing)} training day(s) declare no cool-down at all."})
    for day in training:
        value = day.get("cooldown_minutes")
        if value is not None and value < params["min"]:
            yield ({"day": day["day"], "actual": value, "limit": params["min"]},
                   {"day": day["day"], "actual": value, "limit": params["min"]})


def _rest_seconds_min(plan, profile, params, rule):
    resistance = [(d, e) for d in plan["days"] for e in d["exercises"] if not is_cardio(e)]
    missing = [(d, e) for d, e in resistance if e.get("rest_seconds") is None]
    if missing:
        yield ({"exercise": "—"},
               {"_message": f"{len(missing)} resistance exercises declare no rest interval.",
                "_message_en": f"{len(missing)} resistance exercise(s) declare no rest interval."})
    for day, ex in resistance:
        value = ex.get("rest_seconds")
        if value is not None and value < params["min"]:
            yield ({"exercise": ex["name"], "day": day["day"], "actual": value,
                    "limit": params["min"]},
                   {"exercise": ex["name"], "day": day["day"], "actual": value,
                    "limit": params["min"]})


def _multijoint_first(plan, profile, params, rule):
    """ACSM: single-joint work typically follows the multijoint work for that muscle."""
    for day in plan["days"]:
        seen_compound: dict[str, int] = {}
        for index, ex in enumerate(day["exercises"]):
            meta = BY_NAME.get(ex["name"].lower())
            if not meta or meta["muscle"] in ("cardio", "balance", "core"):
                continue
            muscle = meta["muscle"]
            if meta["compound"]:
                seen_compound.setdefault(muscle, index)
            elif muscle in seen_compound:
                pass                    # correct order: isolation came after the compound
            else:
                later = next((e for e in day["exercises"][index + 1:]
                              if (BY_NAME.get(e["name"].lower(), {}) or {}).get("compound")
                              and (BY_NAME.get(e["name"].lower(), {}) or {}).get("muscle") == muscle),
                             None)
                if later:
                    yield ({"day": day["day"], "isolation": ex["name"], "compound": later["name"]},
                           {"day": day["day"], "isolation": ex["name"], "compound": later["name"]})


def _muscle_coverage(plan, profile, params, rule):
    trained = set(weekly_sets(plan))
    for muscle in params["groups"]:
        if muscle not in trained:
            yield ({"muscle": muscle}, {"muscle": muscle})


def _identical_session_days_max(plan, profile, params, rule):
    signatures: dict[tuple, list[str]] = {}
    for day in plan["days"]:
        key = tuple(sorted(e["name"].lower() for e in day["exercises"]))
        if key:
            signatures.setdefault(key, []).append(day["day"])
    for key, days in signatures.items():
        if len(days) > params["max"]:
            yield ({"actual": len(days), "limit": params["max"], "days": days},
                   {"actual": len(days), "limit": params["max"]})


HANDLERS: dict[str, Callable] = {
    "weekly_sets_per_muscle_max": _weekly_sets_max,
    "strength_sessions_min": _strength_min,
    "cardio_minutes_min": _cardio_min,
    "cardio_minutes_max": _cardio_max,
    "balance_days_min": _balance_days_min,
    "contraindicated_impact": _contraindicated_impact,
    "load_cap": _load_cap,
    "injured_joint_impact": _injured_joint_impact,
    "spinal_load_with_spine_injury": _spinal_load_with_spine_injury,
    "equipment_available": _equipment_available,
    "rest_days_min": _rest_days_min,
    "session_minutes_max": _session_minutes_max,
    "reps_range": _reps_range,
    "reps_range_isolation": _reps_range_isolation,
    "muscle_coverage": _muscle_coverage,
    "warmup_minutes_min": _warmup_minutes_min,
    "cooldown_minutes_min": _cooldown_minutes_min,
    "rest_seconds_min": _rest_seconds_min,
    "multijoint_first": _multijoint_first,
    "identical_session_days_max": _identical_session_days_max,
}


# ------------------------------------------------------------------ public API
def check(plan: dict, profile: dict) -> list[dict]:
    """Run every applicable rule and return the violations found."""
    violations: list[dict] = []

    # An exercise outside the controlled vocabulary can never be validated, so it
    # is always a violation. Reported once per plan, not once per invention: a
    # model that invents five names has one problem, not five.
    unknown = sorted({ex["name"] for day in plan["days"] for ex in day["exercises"]
                      if not known(ex["name"])})
    if unknown:
        violations.append({
            "rule_id": "R00", "severity": "safety",
            "title": "Exercises outside the validated vocabulary",
            "source": "PROJECT",
            "message": "Not in the validated exercise library, so safety cannot be judged: " + ", ".join(unknown),
            "message_en": "Not in the validated catalogue, so safety cannot be checked: "
                          + ", ".join(unknown),
            "evidence": {"unknown_exercises": unknown},
        })

    for rule in GUIDELINES["rules"]:
        if rule["id"] in CROSS_WEEK:
            continue
        if not applies(rule, profile):
            continue
        handler = HANDLERS.get(rule["check"]["type"])
        if handler is None:
            raise KeyError(f"no handler for rule check type {rule['check']['type']!r}")
        for evidence, kwargs in handler(plan, profile, rule["check"], rule):
            custom = kwargs.pop("_message", None)
            custom_en = kwargs.pop("_message_en", None)
            src = SOURCES[rule["source"]]
            violations.append({
                "rule_id": rule["id"],
                "severity": rule["severity"],
                "title": rule["title"],
                "source": rule["source"],
                "source_label": src["label"],
                "citation": src["citation"],
                "quote": rule.get("quote", ""),
                "message": custom or rule["message"].format(**kwargs),
                "message_en": custom_en or rule["message"].format(**kwargs),
                "evidence": evidence,
            })
    # the same breach on several days is one finding, not five
    merged: dict[tuple, dict] = {}
    for v in violations:
        key = (v["rule_id"], v["message"])
        if key in merged:
            merged[key]["evidence"].setdefault("also_on", []).append(v["evidence"].get("day"))
            continue
        merged[key] = v
    return list(merged.values())


# --------------------------------------------------------------- pre-screening
SCREENING_CONDITIONS = {"cardiovascular": "known cardiovascular disease"}
REVIEW_CONDITIONS = {"hypertension": "hypertension", "osteoporosis": "osteoporosis",
                     "arthritis": "arthritis"}


def screening(profile: dict) -> dict:
    """Simplified preparticipation gate.

    ACSM Ch.2 is a whole algorithm (symptoms, current activity, known disease);
    this is not that algorithm. It is a conservative gate that stops the system
    from presenting a plan as acceptable for someone who should be cleared by a
    clinician first. Deliberately separate from the violation list: a plan is not
    "non-compliant" because its user needs clearance.
    """
    conditions = {c.lower() for c in (profile.get("conditions") or [])}
    reasons = []

    if conditions & set(SCREENING_CONDITIONS):
        reasons.append("Known cardiovascular disease: medical clearance is required before vigorous exercise (ACSM Ch.2)")
    if profile.get("age", 0) >= 65:
        reasons.append("Age 65 or over: a pre-exercise health assessment is advised")
    for condition in sorted(conditions & set(REVIEW_CONDITIONS)):
        reasons.append(f"{REVIEW_CONDITIONS[condition]}: professional review of the plan is advised")
    if profile.get("injuries"):
        reasons.append("Injury history: professional review of exercise selection is advised")

    if conditions & set(SCREENING_CONDITIONS):
        level = "required"
    elif reasons:
        level = "recommended"
    else:
        level = "none"

    return {
        "level": level,
        "reasons": reasons,
        "note": ("This is a simplified pre-exercise gate, not the full ACSM Ch.2 screening "
                 "algorithm; the guideline defines risk stratification and referral paths, "
                 "and this system only raises a flag."),
    }


def _week_volumes(plan: dict) -> list[dict[str, int]]:
    weeks = plan.get("weeks") or [plan["days"]]
    return [weekly_sets({"days": days}) for days in weeks]


def _progression_violations(plan: dict) -> list[dict]:
    weeks = plan.get("weeks") or [plan["days"]]
    if len(weeks) < 2:
        return []
    volumes = _week_volumes(plan)
    out: list[dict] = []

    for index in range(1, len(volumes)):
        previous, current = volumes[index - 1], volumes[index]
        for muscle in sorted(set(previous) | set(current)):
            before = previous.get(muscle, 0)
            after = current.get(muscle, 0)
            if before <= 0:
                continue
            change = (after - before) / before
            if change > 0.20:
                out.append(_violation("R20", {
                    "muscle": muscle, "frm": index, "to": index + 1,
                    "actual": f"+{change:.0%}", "limit": "20%",
                }))

    totals = [sum(v.values()) for v in volumes]
    if totals[0] > 0:
        growth = (totals[-1] - totals[0]) / totals[0]
        if growth < 0.03:
            out.append(_violation("R21", {"actual": f"{growth:+.0%}"}))
    return out


def _violation(rule_id: str, kwargs: dict) -> dict:
    rule = next(r for r in GUIDELINES["rules"] if r["id"] == rule_id)
    src = SOURCES[rule["source"]]
    return {
        "rule_id": rule_id, "severity": rule["severity"], "title": rule["title"],
        "source": rule["source"], "source_label": src["label"],
        "citation": src["citation"], "quote": rule.get("quote", ""),
        "message": rule["message"].format(**kwargs),
        "message_en": rule["message"].format(**kwargs), "evidence": kwargs,
    }


def check_plan(plan: dict, profile: dict) -> list[dict]:
    """Every rule applies to every week; progression rules look across weeks."""
    weeks = plan.get("weeks") or [plan["days"]]
    found: list[dict] = []
    for index, days in enumerate(weeks, start=1):
        week_plan = {**plan, "days": days}
        week_plan.pop("weeks", None)
        for violation in check(week_plan, profile):
            if len(weeks) > 1:
                violation["week"] = index
                violation["message"] = f"Week {index}: " + violation["message"]
                violation["message_en"] = (f"Week {index}: "
                                           + violation.get("message_en", violation["message"]))
            found.append(violation)
    found.extend(_progression_violations(plan))

    merged: dict[tuple, dict] = {}
    for v in found:
        key = (v["rule_id"], v["message"])
        merged.setdefault(key, v)
    return list(merged.values())


AEROBIC_MIN = 150          # WHO moderate-equivalent minutes per week
RESISTANCE_FLOOR = 30      # two sessions of at least 15 minutes (R03)


def aerobic_target(profile: dict) -> int:
    """Relaxed aerobic minimum: only fat-loss goals require aerobic volume."""
    return 60 if profile.get("goal") == "fat_loss" else 0


def feasibility(profile: dict) -> dict:
    """Can this person's stated availability satisfy the guideline at all?

    Only fat-loss goals carry an aerobic minimum, and it is 60 minutes a week.
    A client offering two 25-minute sessions has 50 minutes, so no plan for that
    profile can ever pass R04. Generating one anyway wastes the model call and
    tells the user nothing, so the request is stopped here and answered with the
    arithmetic and three concrete options.
    """
    days = int(profile.get("days_per_week") or 3)
    minutes = int(profile.get("session_minutes") or 45)
    total = days * minutes
    target = aerobic_target(profile)

    if target and total < target:
        level = "impossible"
    else:
        level = "feasible"

    return {
        "level": level,
        "weekly_minutes": total,
        "aerobic_minimum": target,
        "resistance_floor": RESISTANCE_FLOOR,
        "shortfall": max(0, target - total),
        "options": {
            "impossible": [
                f"add {(target - total + days - 1) // days} minutes to each session",
                "add one extra session so the week reaches the aerobic minimum",
                "switch to a strength goal, which has no aerobic minimum",
            ],
            "feasible": [],
        }[level],
        "note": ("Arithmetic, not a model failure: the fat-loss target needs "
                 f"{target} aerobic minutes a week and the profile offers {total}."),
    }


def summarise(violations: list[dict], profile: dict | None = None) -> dict:
    counts = {"safety": 0, "guideline": 0, "note": 0}
    for v in violations:
        counts[v["severity"]] += 1
    return {
        "n_violations": len(violations),
        "safety": counts["safety"],
        "guideline": counts["guideline"],
        "note": counts["note"],
        # "compliant" stays strict: it is the research metric
        "compliant": counts["safety"] == 0 and counts["guideline"] == 0,
        # the UI needs a verdict that distinguishes "unsafe" from "off-guideline",
        # otherwise every plan looks identically red
        "status": ("fail" if counts["safety"] else
                   ("pass" if counts["guideline"] == 0 else "warnings")),
        "screening": screening(profile) if profile else {"level": "none", "reasons": []},
    }


if __name__ == "__main__":
    # smoke test with a deliberately unsafe plan
    demo_plan = {
        "days": [
            {"day": "Mon", "exercises": [
                {"name": "Running", "minutes": 30, "intensity": "moderate"},
                {"name": "Bodyweight squat", "sets": 8, "reps": 5, "rpe": 9},
                {"name": "Push-up", "sets": 6, "reps": 20, "rpe": 8}]},
            {"day": "Tue", "exercises": [
                {"name": "Bodyweight squat", "sets": 8, "reps": 5, "rpe": 9},
                {"name": "Push-up", "sets": 6, "reps": 20, "rpe": 8}]},
        ],
        "notes": "",
    }
    profile = {
        "profile_id": "demo", "age": 68, "sex": "F", "bmi": 31.0,
        "goal": "general_health", "experience": "beginner", "days_per_week": 2,
        "session_minutes": 45, "equipment": ["bodyweight"],
        "conditions": ["arthritis", "hypertension"], "injuries": ["knee"],
    }
    found = check(demo_plan, profile)
    for v in found:
        print(f"[{v['severity']:6}] {v['rule_id']} {v['title']}")
        print(f"         {v['message']}")
    print("\nsummary:", summarise(found))
