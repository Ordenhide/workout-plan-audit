"""Apply edit operations to a plan.

The reviser used to be asked for a rewritten plan, which overran the token
budget and truncated on any three-week block. It now emits a small patch and
this module applies it deterministically, so a failed revision costs one call
instead of corrupting the plan.
"""
from __future__ import annotations

import copy


def _allowed(name: str, profile: dict | None) -> bool:
    """Would this substitution be legal for this user?"""
    from schema import BY_NAME, LEVEL_ORDER
    meta = BY_NAME.get(name.lower())
    if meta is None:
        return False
    if profile is None:
        return True
    owned = _owned(profile)
    if not (set(meta["equipment"]) & owned):
        return False
    ceiling = LEVEL_ORDER.get(profile.get("experience", "beginner"), 0)
    if LEVEL_ORDER.get(meta.get("level", "beginner"), 0) > ceiling:
        return False
    injuries = {i.lower() for i in (profile.get("injuries") or [])}
    if injuries & {j.lower() for j in meta.get("joints", [])}:
        return False
    if profile.get("age", 30) >= 65 and meta.get("impact") == "high":
        return False
    return True


def apply_patch(plan: dict, edits: list[dict],
                profile: dict | None = None) -> tuple[dict, int]:
    """Apply each edit to every week of the block. Returns (plan, applied_count).

    Edits are applied to all weeks on purpose: a rule violation such as
    "this user owns no dumbbells" is true in week 2 and week 3 as well, so
    fixing only the week that got flagged would leave the block inconsistent.
    """
    new = copy.deepcopy(plan)
    weeks = new.get("weeks") or [new["days"]]
    applied = 0

    for edit in edits or []:
        if not isinstance(edit, dict):
            continue
        action = str(edit.get("action", "")).lower().strip()
        target = str(edit.get("exercise", "")).strip().lower()
        day_name = str(edit.get("day", "")).strip()[:3].title()
        replacement = str(edit.get("with_exercise", "")).strip()
        if not target or action not in {"remove", "replace", "adjust"}:
            continue

        for week in weeks:
            for day in week:
                if day_name and day.get("day") != day_name:
                    continue
                kept = []
                for exercise in day["exercises"]:
                    if exercise["name"].lower() != target:
                        kept.append(exercise)
                        continue

                    if action == "remove":
                        applied += 1          # drop it: the exercise disappears
                    elif action == "replace" and replacement:
                        if not _allowed(replacement, profile):
                            continue          # skip a substitution that is unsafe
                        kept.append({**exercise, "name": replacement})
                        applied += 1
                    elif action == "adjust":
                        if edit.get("sets"):
                            exercise["sets"] = int(edit["sets"])
                        if edit.get("reps"):
                            exercise["reps"] = int(edit["reps"])
                        kept.append(exercise)
                        applied += 1
                    else:
                        kept.append(exercise)
                day["exercises"] = kept

    new["days"] = weeks[0]
    return new, applied


def summarise_edits(edits: list[dict]) -> str:
    """One line describing the patch, for logs and the UI."""
    if not edits:
        return "no edits"
    parts = []
    for edit in edits[:4]:
        action = edit.get("action", "?")
        target = edit.get("exercise", "?")
        if action == "replace":
            parts.append(f"replace {target} -> {edit.get('with_exercise', '?')}")
        elif action == "adjust":
            parts.append(f"adjust {target}")
        else:
            parts.append(f"remove {target}")
    extra = "" if len(edits) <= 4 else f" (+{len(edits) - 4} more)"
    return "; ".join(parts) + extra


# ------------------------------------------------------------------ auto-repair
def _aerobic_option(profile: dict) -> str | None:
    """Pick a cardio exercise this user can actually do, from the live catalogue."""
    from schema import BY_NAME, LEVEL_ORDER
    owned = _owned(profile)
    ceiling = LEVEL_ORDER.get(profile.get("experience", "beginner"), 0)
    age = profile.get("age", 30)
    best = None
    for name, meta in BY_NAME.items():
        if meta.get("muscle") != "cardio":
            continue
        if not (set(meta["equipment"]) & owned):
            continue
        if LEVEL_ORDER.get(meta.get("level", "beginner"), 0) > ceiling:
            continue
        if age >= 65 and meta.get("impact") == "high":
            continue
        if meta.get("impact") == "low":
            return meta["name"]          # prefer low impact
        best = best or meta["name"]
    return best


def _owned(profile: dict) -> set[str]:
    return {e.lower() for e in (profile.get("equipment") or [])} | {"bodyweight"}


def _catalogue():
    import schema
    return schema.BY_NAME


def _substitute(name: str, profile: dict) -> str | None:
    """A same-muscle exercise this user can actually do safely.

    Must apply the same filters as the candidate shortlist. With 849 exercises
    the first same-muscle match is often a harder movement, and substituting it
    in made the repair loop *add* safety breaches instead of removing them.
    """
    from schema import BY_NAME, LEVEL_ORDER
    meta = BY_NAME.get(name.lower())
    if not meta:
        return None
    owned = _owned(profile)
    ceiling = LEVEL_ORDER.get(profile.get("experience", "beginner"), 0)
    injuries = {i.lower() for i in (profile.get("injuries") or [])}
    age = profile.get("age", 30)

    for other_name, other in BY_NAME.items():
        if other["muscle"] != meta["muscle"] or other_name == name.lower():
            continue
        if other.get("category", "strength") not in ("strength", "cardio"):
            continue
        if not (set(other["equipment"]) & owned):
            continue
        if LEVEL_ORDER.get(other.get("level", "beginner"), 0) > ceiling:
            continue
        if injuries & {j.lower() for j in other.get("joints", [])}:
            continue
        if age >= 65 and other.get("impact") == "high":
            continue
        return other["name"]
    return None


def auto_repair(plan: dict, profile: dict) -> tuple[dict, list[str]]:
    """Mechanical fixes that need no model.

    Used when the reviser returns nothing usable: swap exercises the user cannot
    perform, drop invented movements, and trim sessions that overrun the window.
    Every change is reported so the UI can show what was done and why.
    """
    from schema import estimated_minutes, known, is_cardio as schema_is_cardio

    new = copy.deepcopy(plan)
    weeks = new.get("weeks") or [new["days"]]
    actions: list[str] = []
    owned = _owned(profile)
    window = profile.get("session_minutes", 60) + 15

    for week in weeks:
        for day in week:
            rebuilt = []
            for exercise in day["exercises"]:
                name = exercise["name"]
                if not known(name):
                    actions.append(f"removed unknown exercise {name}")
                    continue
                meta = _catalogue()[name.lower()]
                if not (owned & {e.lower() for e in meta["equipment"]}):
                    replacement = _substitute(name, profile)
                    if replacement:
                        actions.append(f"replaced {name} with {replacement} (equipment)")
                        rebuilt.append({**exercise, "name": replacement})
                    else:
                        actions.append(f"removed {name} (equipment unavailable)")
                    continue
                rebuilt.append(exercise)

            # trim from the end until the session fits the window
            day["exercises"] = rebuilt
            guard = 0
            while estimated_minutes(day) > window and day["exercises"] and guard < 12:
                dropped = day["exercises"].pop()
                actions.append(f"dropped {dropped['name']} on {day['day']} (session overran)")
                guard += 1

    # 1) fill in the structural fields a model often omits
    for week in weeks:
        for day in week:
            if not day["exercises"]:
                continue
            if not day.get("warmup_minutes"):
                day["warmup_minutes"] = 8
                actions.append(f"set an 8 min warm-up on {day['day']}")
            if not day.get("cooldown_minutes"):
                day["cooldown_minutes"] = 5
                actions.append(f"set a 5 min cool-down on {day['day']}")

    # 2) bring rep counts inside the ACSM range
    from schema import BY_NAME
    for week in weeks:
        for day in week:
            for exercise in day["exercises"]:
                meta = BY_NAME.get(exercise["name"].lower())
                if not meta or meta.get("metric") == "seconds" or not exercise.get("reps"):
                    continue
                low, high = (8, 12) if meta["compound"] else (8, 15)
                if exercise["reps"] < low:
                    actions.append(f"raised {exercise['name']} reps {exercise['reps']}->{low}")
                    exercise["reps"] = low
                elif exercise["reps"] > high:
                    actions.append(f"lowered {exercise['name']} reps {exercise['reps']}->{high}")
                    exercise["reps"] = high

    # 3) top up aerobic volume per week, only for fat-loss goals
    from schema import cardio_minutes, is_cardio, BY_NAME
    aerobic = _aerobic_option(profile) if profile.get("goal") == "fat_loss" else None
    target = 60
    for week in weeks:
        if not aerobic:
            break
        deficit = target - cardio_minutes({"days": week})
        for day in week:
            if deficit <= 0:
                break
            if not day["exercises"]:
                continue          # a rest day stays a rest day
            # no headroom: drop resistance moves (keep >=2) to make space for cardio
            while window - estimated_minutes(day) < 20:
                res = [e for e in day["exercises"] if not is_cardio(e)]
                if len(res) <= 1:
                    break
                removed = res[-1]
                day["exercises"].remove(removed)
                actions.append(f"removed {removed['name']} on {day['day']} to make room for aerobic work")
            room = window - estimated_minutes(day)
            if room < 10:
                continue
            add = min(deficit, room, 30)
            add = (add // 5) * 5
            if add < 5:
                continue
            if not day.get("warmup_minutes"):
                day["warmup_minutes"] = 5
            if not day.get("cooldown_minutes"):
                day["cooldown_minutes"] = 5
            day["exercises"].append({"name": aerobic, "sets": None, "reps": None,
                                     "minutes": add, "rpe": None, "rest_seconds": None,
                                     "intensity": "moderate"})
            deficit -= add
            actions.append(f"added {add} min {aerobic} on {day['day']} (aerobic minimum)")

    # 4) re-trim: adding aerobic minutes can push a session back over the window
    for week in weeks:
        for day in week:
            guard = 0
            while estimated_minutes(day) > window and day["exercises"] and guard < 12:
                keep = [e for e in day["exercises"] if schema_is_cardio(e)]
                pool = [e for e in day["exercises"] if not schema_is_cardio(e)]
                if not pool:
                    break
                dropped = pool[-1]
                day["exercises"].remove(dropped)
                actions.append(f"dropped {dropped['name']} on {day['day']} (session overran)")
                guard += 1

    # 5) cover any major muscle group the week never trains
    from schema import weekly_sets, LEVEL_ORDER
    groups = ["quads", "hamstrings", "glutes", "chest", "back", "shoulders", "core"]
    ceiling = LEVEL_ORDER.get(profile.get("experience", "beginner"), 0)
    injuries = {i.lower() for i in (profile.get("injuries") or [])}
    age = profile.get("age", 30)
    for week in weeks:
        trained = {m for m in weekly_sets({"days": week}) if m != "unknown"}
        for muscle in [g for g in groups if g not in trained]:
            pick = None
            for name, meta in BY_NAME.items():
                if meta["muscle"] != muscle:
                    continue
                if not (set(meta["equipment"]) & owned):
                    continue
                if LEVEL_ORDER.get(meta.get("level", "beginner"), 0) > ceiling:
                    continue
                if injuries & {j.lower() for j in meta.get("joints", [])}:
                    continue
                if age >= 65 and meta.get("impact") == "high":
                    continue
                if meta.get("metric") == "seconds":
                    continue
                pick = meta["name"]
                break
            if not pick:
                continue
            # the day with the most headroom takes the extra movement
            open_days = [d for d in week if d["exercises"] and window - estimated_minutes(d) >= 9]
            if not open_days:
                continue
            target = max(open_days, key=lambda d: window - estimated_minutes(d))
            target["exercises"].append({"name": pick, "sets": 2, "reps": 10, "rpe": 6,
                                        "rest_seconds": 90, "minutes": None,
                                        "intensity": None})
            actions.append(f"added {pick} on {target['day']} (nothing trained {muscle})")

    new["days"] = weeks[0]
    return new, actions
