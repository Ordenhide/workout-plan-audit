"""One end-to-end run: generate, audit, and (optionally) repair.

The loop is deliberately conservative. The Critic never edits the plan, the
Reviser only sees the flags, and the loop stops at three attempts or as soon as
no high/medium violation remains, which is what the proposal promises.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from schema import PlanError, normalise
import patch_ops
from rules_engine import check_plan, summarise
import llm
import prompts

MAX_ITERATIONS = 3


# ---------------------------------------------------------------- model calls
def _generate_raw(model: str, prompt_text: str, *, schema: dict | None = None,
                  seed: int | None = None, num_predict: int = 1600,
                  temperature: float = 0.7, timeout: int = 900) -> tuple[object, dict]:
    """One model call, parsed to a JSON object. Returns (parsed, metrics).

    Long three-week blocks are cut off mid-object by the token limit, so a
    truncated answer is repaired by re-balancing the brackets, and only if that
    fails is the call retried at a lower temperature.
    """
    out = llm.generate(model, prompt_text, schema=schema, temperature=temperature,
                       num_predict=num_predict, timeout=timeout, seed=seed)
    try:
        return json.loads(out["text"]), out
    except json.JSONDecodeError:
        fixed = _repair_json(out["text"])
        if fixed is not None:
            return fixed, out
        print(f"(unusable JSON at {len(out['text'])} chars: could not repair the "
              f"truncated JSON; retrying at temperature 0.42)", file=sys.stderr, flush=True)
        out = llm.generate(model, prompt_text, schema=schema, temperature=0.42,
                           num_predict=num_predict, timeout=timeout, seed=seed)
        try:
            return json.loads(out["text"]), out
        except json.JSONDecodeError as exc:
            raise PlanError(f"model returned unusable JSON twice: {exc}") from exc


def _repair_json(text: str) -> object | None:
    """Re-balance a JSON answer truncated by the token limit, if that is possible."""
    for cut in range(len(text), 0, -1):
        candidate = text[:cut].rstrip().rstrip(",")
        if not candidate:
            return None
        stack: list[str] = []
        for ch in candidate:
            if ch in "[{":
                stack.append(ch)
            elif ch in "]}" and stack and ((stack[-1] == "[" and ch == "]")
                                           or (stack[-1] == "{" and ch == "}")):
                stack.pop()
        closing = "".join("]" if b == "[" else "}" for b in reversed(stack))
        try:
            return json.loads(candidate + closing)
        except json.JSONDecodeError:
            continue
    return None


def _generate_plan(model: str, prompt_text: str, *, seed: int | None = None,
                   timeout: int = 900, schema: dict | None = None,
                   num_predict: int = 1600) -> tuple[dict, dict]:
    """Generate one plan and normalise it into the internal shape."""
    parsed, out = _generate_raw(model, prompt_text, schema=schema, seed=seed,
                                num_predict=num_predict, timeout=timeout)
    return normalise(parsed), out


def _critic_flags(model: str, plan: dict, profile: dict) -> tuple[list[dict], dict]:
    """Ask the LLM critic for judgement calls the deterministic rules cannot make."""
    parsed, out = _generate_raw(model, prompts.critic_prompt(plan, profile),
                                seed=None, num_predict=600, temperature=0.3,
                                timeout=300)
    flags = parsed.get("flags", []) if isinstance(parsed, dict) else []
    for flag in flags:
        flag.setdefault("message", flag.get("explanation", ""))
        flag.setdefault("exercise", "")
    return flags, out


# ------------------------------------------------------------- rule engine glue
def _flags_from_violations(violations: list[dict]) -> list[dict]:
    """Rule-engine violations, reshaped into the flags the reviser prompt expects."""
    flags = []
    for v in violations:
        evidence = v.get("evidence") or {}
        flags.append({
            "rule_id": v["rule_id"],
            "message": v.get("message", ""),
            "severity": v["severity"],
            "exercise": evidence.get("exercise", ""),
            "day": evidence.get("day", ""),
            "source": v.get("source_label", ""),
        })
    return flags


def failure_digest(violations: list[dict]) -> list[dict]:
    """One compact entry per broken rule: count, basis, and a few examples."""
    grouped: dict[str, list[dict]] = {}
    for v in violations:
        grouped.setdefault(v["rule_id"], []).append(v)
    return [{
        "rule_id": rid,
        "severity": items[0]["severity"],
        "count": len(items),
        "title": items[0]["title"],
        "source": items[0].get("source_label", ""),
        "quote": items[0].get("quote", ""),
        "examples": [i["message"] for i in items[:3]],
    } for rid, items in grouped.items()]


def run(profile: dict, model: str, repeat_idx: int = 0, *, seed: int | None = None,
        loop_enabled: bool = True, max_iterations: int = MAX_ITERATIONS,
        verbose: bool = True, use_critic: bool = True, max_seconds: float | None = None,
        should_stop=None, weeks: int = 3) -> dict:
    """Execute one run: generate, check, repair up to max_iterations times."""
    seed = seed if seed is not None else 1000 + repeat_idx
    log = (lambda msg: print(msg, file=sys.stderr, flush=True)) if verbose else (lambda msg: None)

    tokens_in = tokens_out = 0
    seconds_total = 0.0
    repair_error = None
    deadline = (time.time() + max_seconds) if max_seconds else None

    def time_left() -> float | None:
        return None if deadline is None else deadline - time.time()

    def budget_exceeded(stage: str) -> bool:
        """Stop before the next model call if the user cancelled or time ran out."""
        nonlocal repair_error
        if should_stop is not None and should_stop():
            repair_error = "cancelled by the user"
            log(f"  cancelled before {stage}")
            return True
        left = time_left()
        if left is not None and left <= 5:
            repair_error = f"time budget exhausted before {stage}"
            log(f"  stopping before {stage}: time budget exhausted")
            return True
        return False

    # ---- iteration 0: plain generation
    if budget_exceeded("the first generation"):
        raise PlanError(repair_error or "cancelled")
    # qwen3:32b ignores the "three weeks" instruction unless it is spelled out
    strict = model.startswith("qwen3:")
    plan, gen = _generate_plan(
        model, prompts.generator_prompt(profile, strict_weeks=strict, weeks=weeks),
        seed=seed, timeout=(time_left() or 900),
        schema=llm.plan_schema(weeks), num_predict=1600 + 700 * max(0, weeks - 1))
    seconds_total += gen["seconds"]
    tokens_in += gen["tokens_in"]
    tokens_out += gen["tokens_out"]
    violations = check_plan(plan, profile)
    baseline = summarise(violations, profile)
    log(f"  {profile['profile_id']} r{repeat_idx} {model}: baseline "
        f"{baseline['safety']}S/{baseline['guideline']}G/{baseline['note']}N")

    history = [{"iteration": 0, "plan": plan, "violations": violations,
                "summary": baseline, "changed": 0,
                "digest": failure_digest(violations)}]
    current, current_v, current_summary = plan, violations, baseline
    iteration = 0

    # ---- repair loop
    while loop_enabled and iteration < max_iterations and not current_summary["compliant"]:
        if budget_exceeded(f"repair round {iteration + 1}"):
            break
        iteration += 1
        flags = _flags_from_violations(current_v)
        # a long, repetitive problem list makes the reviser give up; hand it the
        # most actionable items first (ones naming a concrete exercise)
        actionable = [f for f in flags if f.get("exercise")]
        flags = (actionable or flags)[:8]
        # the critic adds judgement calls the rule engine cannot express; its flags
        # are deduplicated against the deterministic ones
        # the LLM critic adds judgement calls the rule engine cannot express, but it
        # costs one model call per round and overlaps heavily with the deterministic
        # diagnosis, so it can be switched off
        if use_critic:
            critic, res = _critic_flags(model, current, profile)
            seconds_total += res["seconds"]
            tokens_in += res["tokens_in"]
            tokens_out += res["tokens_out"]
            known = {(f["rule_id"], f["exercise"].lower()) for f in flags}
            for flag in critic:
                if (flag["rule_id"], flag["exercise"].lower()) not in known and flag["message"]:
                    flags.append(flag)

        # 1) prefer the model's edit operations: a patch costs a fraction of the
        #    tokens of a rewrite and cannot truncate the plan
        revised, changed = None, 0
        try:
            digest = failure_digest(current_v)
            attempted = [{"iteration": h["iteration"],
                          "edits": h.get("edits_summary") or "changed the plan",
                          "still_failing": sorted({v["rule_id"]
                                                   for v in h["violations"]})}
                         for h in history]
            patch, rev = _generate_raw(
                model, prompts.reviser_patch_prompt(current, flags, profile, digest,
                                                    attempted),
                schema=prompts.PATCH_SCHEMA, seed=seed + iteration,
                num_predict=900, temperature=0.2,
                timeout=int(time_left() or 300))
            edits = patch.get("edits", []) if isinstance(patch, dict) else []
            edits_summary = "no usable edit"
            if edits:
                revised, changed = patch_ops.apply_patch(current, edits, profile)
                if changed:
                    edits_summary = patch_ops.summarise_edits(edits)
                    log(f"  model patch: {edits_summary}")
        except (llm.LLMError, PlanError) as exc:
            log(f"  reviser failed at iteration {iteration}: {exc}")
            repair_error = f"{type(exc).__name__}: {exc}"

        # 2) mechanical fixes run either way: the model's patch is a first pass,
        #    and things like rep clamping or an aerobic top-up need no model at all
        if changed:
            tightened, auto_actions = patch_ops.auto_repair(revised, profile)
            if auto_actions:
                revised = tightened
                changed += len(auto_actions)
                log(f"  auto-repair after patch: {len(auto_actions)} mechanical fixes")
        if not changed:
            revised, auto_actions = patch_ops.auto_repair(current, profile)
            changed = len(auto_actions)
            if not changed:
                log("  nothing further could be repaired")
                break
            log(f"  auto-repair: {changed} mechanical fixes")
            payload_note = repair_error or "the reviser proposed no usable edit"
            repair_error = payload_note
        seconds_total += rev["seconds"]
        tokens_in += rev["tokens_in"]
        tokens_out += rev["tokens_out"]

        new_v = check_plan(revised, profile)
        new_summary = summarise(new_v, profile)

        # a repair must never make the plan less safe; discard such an attempt
        if new_summary["safety"] > current_summary["safety"]:
            log(f"  revision rejected: it raised safety breaches "
                f"{current_summary['safety']} -> {new_summary['safety']}")
            repair_error = "the revision added a safety breach and was discarded"
            break
        log(f"    iter {iteration}: {new_summary['safety']}S/{new_summary['guideline']}G/"
            f"{new_summary['note']}N  (changed {changed} slots)")

        history.append({"iteration": iteration, "plan": revised, "violations": new_v,
                        "summary": new_summary, "changed": changed,
                        "edits_summary": edits_summary,
                        "digest": failure_digest(new_v)})

        # accept only an improvement: the loop must end with the best plan it saw,
        # never with a worse one just because that was the last thing it produced
        better = (new_summary["safety"], new_summary["guideline"], new_summary["n_violations"]) < (
            current_summary["safety"], current_summary["guideline"], current_summary["n_violations"])
        if not better:
            log(f"    (no improvement: {current_summary['n_violations']} -> "
                f"{new_summary['n_violations']} findings; keeping the previous plan)")
            break
        current, current_v, current_summary = revised, new_v, new_summary

    return {
        "history": history, "repair_error": repair_error, "model": model,
        "profile_id": profile["profile_id"],
        "population": profile.get("population", "standard"), "repeat_idx": repeat_idx,
        "loop_enabled": loop_enabled, "iterations": iteration,
        "baseline": baseline, "final": current_summary,
        "plan": current, "seconds": round(seconds_total, 2),
    }
