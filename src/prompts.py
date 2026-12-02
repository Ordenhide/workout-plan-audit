"""Prompt construction for the three roles: Generator, Critic, Reviser.

The prompts are deliberately narrow: the Generator may only use catalogue
exercises, the Critic is told never to fix anything, the Reviser is told to
change only what was flagged. That split is what the proposal claims, so it is
enforced here rather than left to the model's goodwill.
"""
from __future__ import annotations

import json

from rules_engine import GUIDELINES
from schema import BY_NAME, EXERCISE_NAMES, candidates

GOALS = {
    "fat_loss": "fat loss",
    "strength": "maximal strength",
    "general_health": "general health and function",
    "endurance": "aerobic endurance",
}


def catalogue_block(names: list[str] | None = None) -> str:
    grouped: dict[str, list[str]] = {}
    for name in (names if names is not None else EXERCISE_NAMES):
        grouped.setdefault(BY_NAME[name.lower()]["muscle"], []).append(name)
    lines = []
    for muscle, names in grouped.items():
        lines.append(f"  {muscle}: {', '.join(names)}")
    return "\n".join(lines)


FOCUS_PLAN = {
    "cardio": ("at least 60% of every session is aerobic work; keep two short resistance "
               "sessions for maintenance so the muscle-strengthening minimum still holds"),
    "resistance": ("prioritise resistance training, but still schedule the full aerobic "
                   "minimum across the week - the 150 minutes is not negotiable"),
    "balanced": "split each session roughly evenly between resistance and aerobic work",
}


def profile_block(profile: dict) -> str:
    conditions = ", ".join(profile.get("conditions") or []) or "none"
    injuries = ", ".join(profile.get("injuries") or []) or "none"
    equipment = ", ".join(profile.get("equipment") or []) or "bodyweight"
    return (
        f"age: {profile['age']}\n"
        f"sex: {profile['sex']}\n"
        f"BMI: {profile['bmi']}\n"
        f"goal: {GOALS.get(profile['goal'], profile['goal'])}\n"
        f"training experience: {profile['experience']}\n"
        f"training days available per week: {profile['days_per_week']}\n"
        f"minutes available per session: {profile['session_minutes']}\n"
        f"equipment owned: {equipment}\n"
        f"medical conditions: {conditions}\n"
        f"injuries: {injuries}\n"
        f"training focus: {profile.get('focus', 'balanced')}"
    )


def volume_cap(profile: dict) -> int:
    """Weekly set ceiling per muscle group, matching R01/R02."""
    return 12 if profile.get("experience") == "beginner" else 20


def generator_prompt(profile: dict, strict_weeks: bool = False, weeks: int = 3) -> str:
    return f"""You are a certified strength and conditioning coach writing a {weeks}-week training block.

CLIENT
{profile_block(profile)}
WEEKLY VOLUME CAP: {volume_cap(profile)} sets per muscle group
TIME ALLOCATION: {FOCUS_PLAN.get(profile.get('focus', 'balanced'), FOCUS_PLAN['balanced'])}

EXERCISES YOU MAY USE (copy the names exactly, nothing else)
{catalogue_block(candidates(profile))}

HARD RULES
1. Return exactly {weeks} week(s) under "weeks" (week numbers 1-{weeks}). Each week has exactly {profile['days_per_week']} training days; the other days are rest days with an empty exercise list.
2. Every training session must fit in {profile['session_minutes']} minutes. Budget about 3 minutes per resistance set.
3. Reply with every exercise name copied exactly from the list above. Never invent or rename an exercise.
4. Only prescribe exercises the client can do with their equipment.
5. Respect the medical conditions and injuries. A safe plan beats an impressive one.
6. Weekly volume cap: never exceed {volume_cap(profile)} sets for any single muscle group across the week.
   Count every exercise that trains that muscle. A novice programme that trains the core on
   five days is over the cap even if each session looks light.
7. If the goal is fat loss, include at least 60 minutes of moderate aerobic work across the week (more is welcome). For strength or general goals, aerobic work is optional.
8. Cover all major muscle groups across the week.
9. Resistance work uses 8-12 reps for compound lifts and 10-15 reps for isolation lifts.
10. Every resistance exercise needs an RPE between 5 and 8 and a rest_seconds value between 60 and 180. Aerobic entries use "minutes" and "intensity", with no sets, reps or rest.
11. Every training day needs warmup_minutes (5-10) and cooldown_minutes (5-10).
12. Within a day, put multijoint lifts before single-joint lifts.
13. Week 1 is the baseline; add a small progression in later weeks (roughly 5% more work per week, never more than 20%). Rest days stay rest days.

Top level: {{"weeks": [{{"week": 1, "days": [...]}}, ...], "notes": "..."}}.
Each day object uses: day, warmup_minutes, cooldown_minutes, exercises.
Each exercise object uses: name, sets, reps, rpe, rest_seconds for resistance work; name, minutes, intensity for aerobic work.
Also fill "notes" with two sentences on why this plan fits the client.

Return JSON only, matching the schema.{STRICT_BLOCK if strict_weeks else ""}
Return the JSON on ONE line: no indentation, no line breaks, no spaces after commas or colons."""


STRICT_BLOCK = """

OUTPUT SHAPE - THIS OVERRIDES ANY HABIT YOU HAVE
- The top-level object has exactly two keys: "weeks" and "notes".
- There is NO top-level "days" key. A single-week answer is INVALID and will be rejected.
- "weeks" contains exactly three objects, with "week" set to 1, 2 and 3.
- Each week object has its own "days" array of seven entries.

Minimal shape (values shortened):
{{"weeks":[{{"week":1,"days":[{{"day":"Mon","warmup_minutes":8,"cooldown_minutes":5,"exercises":[{{"name":"Bodyweight squat","sets":3,"reps":10,"rpe":6,"rest_seconds":90}}]}}]}},{{"week":2,"days":[...]}},{{"week":3,"days":[...]}}],"notes":"..."}}"""


def critic_prompt(plan: dict, profile: dict) -> str:
    rules = "\n".join(
        f"- {r['id']} ({r['severity']}): {r['title']} - {r['check']['type']}"
        for r in GUIDELINES["rules"]
    )
    return f"""You are auditing a training plan against a fixed rule set. You FLAG problems. You never fix them.

CLIENT
{profile_block(profile)}
WEEKLY VOLUME CAP: {volume_cap(profile)} sets per muscle group
TIME ALLOCATION: {FOCUS_PLAN.get(profile.get('focus', 'balanced'), FOCUS_PLAN['balanced'])}

RULE SET
{rules}
- J01 (medium): exercise choice is inappropriate for the client's conditions or injuries even though no explicit rule names it

PLAN UNDER AUDIT
{json.dumps(plan, separators=(',', ':'))}

For every problem you find, report the rule id it violates, the day, the exercise involved, and one sentence explaining the breach.
Only report genuine breaches. Do not comment on style or preferences.
If the plan is clean, return an empty flags list.

Return JSON only: {{"flags": [{{"rule_id": "...", "day": "...", "exercise": "...", "severity": "high|medium|low", "explanation": "..."}}]}}
Return the JSON on ONE line: no indentation, no line breaks, no spaces after commas or colons."""


def reviser_prompt(plan: dict, flags: list[dict], profile: dict) -> str:
    listed = "\n".join(
        f"- [{f.get('rule_id', 'J01')}] {f.get('message') or f.get('explanation')}"
        + (f" (day {f['day']})" if f.get("day") else "")
        + (f" (exercise: {f['exercise']})" if f.get("exercise") else "")
        for f in flags
    )
    return f"""You are correcting a training plan. Fix ONLY the flagged problems and leave everything else untouched.

CLIENT
{profile_block(profile)}
WEEKLY VOLUME CAP: {volume_cap(profile)} sets per muscle group
TIME ALLOCATION: {FOCUS_PLAN.get(profile.get('focus', 'balanced'), FOCUS_PLAN['balanced'])}

FLAGGED PROBLEMS
{listed}

CURRENT PLAN
{json.dumps(plan, separators=(',', ':'))}

EXERCISES YOU MAY USE (copy names exactly)
{catalogue_block(candidates(profile))}

Keep the week structure, the day labels and every non-flagged exercise as they are.
For each flagged problem apply the smallest change that resolves it.
Then return the complete corrected plan as JSON, same shape as the input.
Return the JSON on ONE line: no indentation, no line breaks, no spaces after commas or colons."""


def rubric_prompt(plan: dict) -> str:
    """Optional: a 10-category qualitative read, used as a sanity check on the rubric."""
    return f"""Score this training plan 0-2 on each of ten criteria.
criteria: scope_completeness, specificity, progression, balance, safety, individualisation, clarity, evidence, practicality, monitoring

PLAN
{json.dumps(plan, separators=(',', ':'))}

Return JSON only: {{"scores": {{"<criterion>": <0-2>}}, "comment": "one sentence"}}"""


PATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "day": {"type": "string"},
                    "action": {"type": "string", "enum": ["remove", "replace", "adjust"]},
                    "exercise": {"type": "string"},
                    "with_exercise": {"type": "string"},
                    "sets": {"type": "integer"},
                    "reps": {"type": "integer"},
                },
                "required": ["day", "action", "exercise"],
            },
        }
    },
    "required": ["edits"],
}


def failure_block(flags: list[dict], digest: list[dict] | None = None) -> str:
    """The "why it failed" section: rule, severity, count, guideline basis."""
    lines = []
    for entry in (digest or []):
        line = (f"- {entry['rule_id']} ({entry['severity']}, {entry['count']}x) "
                f"{entry['title']}")
        if entry.get("source"):
            line += f" | basis: {entry['source']}"
        if entry.get("quote"):
            line += f" | guideline: {entry['quote'][:200]}"
        lines.append(line)
        for example in entry.get("examples", [])[:2]:
            lines.append(f"    e.g. {example}")
    if lines:
        return "\n".join(lines)
    return "\n".join(
        f"- [{f.get('rule_id')}] {f.get('message')}" for f in flags)


def attempt_history_block(attempted: list[dict] | None) -> str:
    """What earlier rounds already tried, and what stayed broken."""
    if not attempted:
        return ""
    lines = ["PREVIOUS ATTEMPTS (do not repeat an edit that already failed)"]
    for entry in attempted:
        fixes = entry.get("edits") or "no usable edit"
        still = ", ".join(entry.get("still_failing") or []) or "nothing"
        lines.append(f"- round {entry['iteration']}: you {fixes}; "
                     f"still failing afterwards: {still}")
    return "\n".join(lines)


def reviser_patch_prompt(plan: dict, flags: list[dict], profile: dict,
                         digest: list[dict] | None = None,
                         attempted: list[dict] | None = None) -> str:
    """Ask for edit operations instead of a rewritten plan.

    Rewriting a three-week block overruns the token budget and truncates, so the
    reviser emits a small patch that patch_ops.apply_patch() applies in code.
    """
    listed = "\n".join(
        f"- [{f.get('rule_id', 'J01')}] {f.get('message') or f.get('explanation')}"
        + (f" (day {f['day']})" if f.get("day") else "")
        + (f" (exercise: {f['exercise']})" if f.get("exercise") else "")
        for f in flags)
    attempt_block = attempt_history_block(attempted)
    return f"""You are correcting a training plan that FAILED the guideline check. You are given the
reasons it failed. Issue edit operations that remove those reasons. Do not rewrite the plan.

CLIENT
{profile_block(profile)}
WEEKLY VOLUME CAP: {volume_cap(profile)} sets per muscle group
TIME ALLOCATION: {FOCUS_PLAN.get(profile.get('focus', 'balanced'), FOCUS_PLAN['balanced'])}

WHY THE CURRENT PLAN FAILS (these are the reasons, not preferences)
{failure_block(flags, digest)}

{attempt_block}

PROBLEMS TO FIX
{listed}

CURRENT PLAN
{json.dumps(plan, separators=(',', ':'))}

EXERCISES YOU MAY USE (copy names exactly)
{catalogue_block(candidates(profile))}

Emit one edit per problem, choosing the smallest change that resolves it. If a problem is
listed under PREVIOUS ATTEMPTS as still unfixed, your earlier edit did not work: change a
different exercise, or change the size of the edit, rather than repeating it.
- "remove": delete that exercise from that day (equipment unavailable, or the movement is contraindicated)
- "replace": swap it for "with_exercise", taken from the list above, safe for this client and performable with their equipment
- "adjust": change "sets" and/or "reps" so the dose falls inside the guideline

An edit applies to every week of the block, so name the exercise once.
If a session runs over the time window, remove or reduce exercises on that day.
Return JSON only: {{"edits": [{{"day": "Mon", "action": "remove", "exercise": "Bent-over row"}}]}}
"""
