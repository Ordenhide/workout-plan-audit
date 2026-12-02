"""Normalise and validate the plan JSON a model returns.

Everything downstream (rule engine, evaluation, diffing) works on the canonical
structure produced here, never on the raw model output. Unknown exercise names
are kept as-is but marked, so the rule engine can flag them instead of the
pipeline crashing on a hallucinated movement.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = json.loads((ROOT / "data" / "exercise_catalogue.json").read_text())
BY_NAME: dict[str, dict] = {e["name"].lower(): e for e in CATALOGUE["exercises"]}
EXERCISE_NAMES = [e["name"] for e in CATALOGUE["exercises"]]

LEVEL_ORDER = {"beginner": 0, "intermediate": 1, "advanced": 2}


def candidates(profile: dict, limit: int = 45) -> list[str]:
    """The exercises worth offering this specific user.

    Sending all 849 names would cost ~4k tokens of prompt on every call and make
    the model's job harder. Filter by equipment, experience and injury first,
    then keep a spread across muscle groups so the plan can still be balanced.
    """
    owned = {e.lower() for e in (profile.get("equipment") or [])} | {"bodyweight"}
    ceiling = LEVEL_ORDER.get(profile.get("experience", "beginner"), 0)
    injuries = {i.lower() for i in (profile.get("injuries") or [])}
    age = profile.get("age", 30)

    usable = []
    for ex in CATALOGUE["exercises"]:
        # mobility drills and assessment tests are not training sets; prescribing
        # "Ankle Dorsiflexion Test" as Monday's main lift is not a plan
        if ex.get("category", "strength") not in ("strength", "cardio"):
            continue
        if not (set(e.lower() for e in ex["equipment"]) & owned):
            continue
        if LEVEL_ORDER.get(ex.get("level", "beginner"), 0) > ceiling:
            continue
        if injuries & {j.lower() for j in ex.get("joints", [])}:
            continue
        if age >= 65 and ex.get("impact") == "high":
            continue
        usable.append(ex["name"])

    if len(usable) <= limit:
        return usable
    # round-robin by muscle group so the shortlist is not all core work
    by_muscle: dict[str, list[str]] = {}
    for ex in CATALOGUE["exercises"]:
        if ex["name"] in usable:
            by_muscle.setdefault(ex["muscle"], []).append(ex["name"])
    picked, depth = [], 0
    while len(picked) < limit and depth < 40:
        for names in by_muscle.values():
            if depth < len(names) and len(picked) < limit:
                picked.append(names[depth])
        depth += 1
    return picked


def url_of(name: str) -> str:
    meta = BY_NAME.get(name.lower())
    return meta.get("url", "") if meta else ""

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# models regularly emit the warm-up as an "exercise" named warmup_minutes; it is
# a field of the day, not a movement, and counting it as an unknown exercise
# inflates the violation rate
WARMUP_RE = re.compile(r"^warm[- ]?up(_minutes)?$", re.I)
COOLDOWN_RE = re.compile(r"^cool[- ]?down(_minutes)?$", re.I)
REST_RE = re.compile(r"^(rest|rest day|off)$", re.I)


class PlanError(ValueError):
    """Raised when a model response cannot be coerced into a usable plan."""


def extract_json(text: str) -> Any:
    """Pull the first JSON object out of a model reply, tolerating prose fences."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start == -1:
        raise PlanError("no JSON object found in model output")
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return _repair_truncated(text[start:i + 1])
    return _repair_truncated(text[start:])


def _repair_truncated(text: str) -> dict:
    """Salvage a JSON object the model cut off mid-stream.

    Walks back to the last complete } or ], re-balances the open containers and
    parses again. Models that hit their token budget mid-plan produce a usable
    partial week rather than nothing at all.
    """
    for cut in range(len(text), 0, -1):
        if text[cut - 1] not in "}]":
            continue
        frag = text[:cut]
        stack, in_str, esc, broken = [], False, False, False
        for ch in frag:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append(ch)
            elif ch in "}]":
                if not stack:
                    broken = True
                    break
                stack.pop()
        if in_str or broken:
            continue
        candidate = frag + "".join("}" if c == "{" else "]" for c in reversed(stack))
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and parsed.get("days"):
            return parsed
    raise PlanError("could not repair the truncated JSON")


def _as_int(value, default=None):
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return int(round(value))
    match = re.search(r"-?\d+", str(value))
    return int(match.group()) if match else default


def _as_days(raw_days: list) -> list[dict]:
    """Accept either the 7-day list or an object keyed by day name."""
    if isinstance(raw_days, dict):
        raw_days = [{"day": k, **(v if isinstance(v, dict) else {"exercises": v})}
                    for k, v in raw_days.items()]
    out: list[dict] = []
    for entry in raw_days or []:
        if not isinstance(entry, dict):
            continue
        day = str(entry.get("day") or entry.get("name") or "").strip()[:3].title()
        if day not in DAYS:
            # keep an unrecognised day but park it at the end rather than dropping data
            day = next((d for d in DAYS if d.lower() == day.lower()), day or "Mon")
        exercises = entry.get("exercises") or entry.get("movements") or []
        if isinstance(exercises, dict):
            exercises = [exercises]
        clean = []
        for ex in exercises:
            if not isinstance(ex, dict):
                continue
            name = str(ex.get("name") or ex.get("exercise") or "").strip()
            if not name:
                continue
            clean.append({
                "name": name,
                "sets": _as_int(ex.get("sets")),
                "reps": _as_int(ex.get("reps")),
                "minutes": _as_int(ex.get("minutes") or ex.get("duration_min")),
                "rpe": _as_int(ex.get("rpe") or ex.get("effort")),
                "rest_seconds": _as_int(ex.get("rest_seconds") or ex.get("rest")),
                "intensity": str(ex.get("intensity") or "moderate").lower(),
            })
        warmup_declared = _as_int(entry.get("warmup_minutes") or entry.get("warmup"))
        cooldown_declared = _as_int(entry.get("cooldown_minutes") or entry.get("cooldown"))
        kept = []
        for ex in clean:
            if WARMUP_RE.match(ex["name"].strip()):
                warmup_declared = warmup_declared or ex.get("minutes")
            elif COOLDOWN_RE.match(ex["name"].strip()):
                cooldown_declared = cooldown_declared or ex.get("minutes")
            elif REST_RE.match(ex["name"].strip()):
                continue
            else:
                kept.append(ex)
        clean = kept

        out.append({
            "day": day,
            "minutes": _as_int(entry.get("minutes") or entry.get("duration")),
            # a plan that omits warm-up/cool-down is a real finding, not a parse error
            "warmup_minutes": warmup_declared,
            "cooldown_minutes": cooldown_declared,
            "exercises": clean,
        })
    if not out:
        raise PlanError("plan has no days")
    return out


def normalise(raw: Any) -> dict:
    """Coerce whatever the model produced into the canonical plan shape."""
    if isinstance(raw, str):
        raw = extract_json(raw)
    if isinstance(raw, dict) and "plan" in raw and isinstance(raw["plan"], dict):
        raw = raw["plan"]
    if not isinstance(raw, dict):
        raise PlanError(f"expected an object, got {type(raw).__name__}")

    raw_weeks = raw.get("weeks")
    weeks = []
    if isinstance(raw_weeks, list) and raw_weeks:
        for entry in raw_weeks:
            if not isinstance(entry, dict):
                continue
            week_days = entry.get("days") or entry.get("schedule") or []
            if week_days:
                weeks.append(_as_days(week_days))
    days = _as_days(raw.get("days") or raw.get("schedule")) if raw.get("days") else (
        weeks[0] if weeks else None)
    if not days:
        raise PlanError("plan has no days")
    if not weeks:
        weeks = [days]
    plan = {
        "days": days,          # week 1, so every downstream consumer keeps working
        "weeks": weeks,
        "notes": str(raw.get("notes") or raw.get("rationale") or "").strip(),
        "progression": str(raw.get("progression") or "").strip(),
    }
    return plan


# ---------------------------------------------------------------- derived views
def muscle_of(name: str) -> str:
    meta = BY_NAME.get(name.lower())
    return meta["muscle"] if meta else "unknown"


def known(name: str) -> bool:
    return name.lower() in BY_NAME


def is_cardio(ex: dict) -> bool:
    """Time-based aerobic work.

    The catalogue has two labels that disagree for eight movements (Mountain
    Climber is annotated muscle=core but category=cardio). A cardio-labelled
    movement written with "minutes" is aerobic work; the same movement written
    with sets and reps is strength work, so the entry form decides.
    """
    if muscle_of(ex["name"]) == "cardio":
        return True
    meta = BY_NAME.get(str(ex["name"]).lower())
    return bool(meta and meta.get("category") == "cardio"
                and ex.get("minutes") is not None)


def weekly_sets(plan: dict) -> dict[str, int]:
    """Sets per muscle group, counting only resistance work."""
    totals: dict[str, int] = {}
    for day in plan["days"]:
        for ex in day["exercises"]:
            if is_cardio(ex):
                continue
            muscle = muscle_of(ex["name"])
            totals[muscle] = totals.get(muscle, 0) + (ex["sets"] or 3)
    return totals


def cardio_minutes(plan: dict) -> int:
    """Moderate-equivalent aerobic minutes (vigorous counts double, per WHO)."""
    total = 0.0
    for day in plan["days"]:
        for ex in day["exercises"]:
            if not is_cardio(ex):
                continue
            minutes = ex["minutes"] or 0
            total += minutes * (2 if ex["intensity"].startswith("vig") else 1)
    return int(round(total))


def strength_sessions(plan: dict) -> int:
    return sum(1 for d in plan["days"] if any(not is_cardio(e) for e in d["exercises"]))


def rest_days(plan: dict) -> int:
    return sum(1 for d in plan["days"] if not d["exercises"]) + (7 - len(plan["days"]))


def estimated_minutes(day: dict) -> int:
    """Estimate real session length: ~3 min per resistance set plus cardio time."""
    minutes = float((day.get("warmup_minutes") or 0) + (day.get("cooldown_minutes") or 0))
    for ex in day["exercises"]:
        if is_cardio(ex):
            minutes += ex["minutes"] or 0
        else:
            minutes += (ex["sets"] or 3) * 3.0
    return int(round(minutes))
