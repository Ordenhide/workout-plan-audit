#!/usr/bin/env python3
"""Local web app: profile JSON in, generated plan + guideline verdict out.

No dependencies beyond the standard library. One background worker means only
one model is ever resident, which is the difference between a stable run and the
Ollama server dying mid-request.

    python web/server.py --port 8787
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import socket
import ssl
import subprocess
import queue
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import llm          # noqa: E402
import pipeline     # noqa: E402
import rules_engine
import advice  # noqa: E402
import schema       # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
MAX_BODY = 512 * 1024
# a hung model call must not block the single worker forever
JOB_TIME_LIMIT = 600

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
WORK: "queue.Queue[tuple[str, list[dict], str, bool, bool, bool, int, bool]]" = queue.Queue()


# --------------------------------------------------------------------- metrics
def plan_metrics(plan: dict) -> dict:
    from schema import weekly_sets
    sets = schema.weekly_sets(plan)
    return {
        "weekly_sets": sum(sets.values()),
        "sets_by_muscle": sets,
        "cardio_minutes": schema.cardio_minutes(plan),
        "strength_days": schema.strength_sessions(plan),
        "rest_days": schema.rest_days(plan),
        "exercises": len({e["name"] for d in plan["days"] for e in d["exercises"]}),
        "weeks": len(plan.get("weeks") or [plan["days"]]),
        "sets_per_week": [sum(weekly_sets({"days": w}).values())
                          for w in (plan.get("weeks") or [plan["days"]])],
    }


def _severity_key(summary: dict) -> tuple:
    """Rank attempts: fewest safety breaches first, then fewest guideline breaches."""
    return (summary["safety"], summary["guideline"], summary["note"])


def pick_best(history: list[dict]) -> int:
    """The reviser sometimes makes a plan worse, so keep the best attempt, not the last."""
    return min(range(len(history)), key=lambda i: _severity_key(history[i]["summary"]))


def attach_videos(plan: dict) -> dict:
    """Add the YouTube link for each exercise so the UI can play it inline."""
    for day in plan.get("days", []):
        for exercise in day.get("exercises", []):
            exercise["url"] = schema.url_of(exercise["name"])
    return plan


def build_result(profile: dict, plan: dict, seconds: float,
                 history: list[dict] | None = None, best: int = 0,
                 original: dict | None = None) -> dict:
    violations = rules_engine.check_plan(plan, profile)
    summary = rules_engine.summarise(violations, profile)
    rounds = []
    if history:
        for entry in history:
            rounds.append({
                "iteration": entry["iteration"],
                "safety": entry["summary"]["safety"],
                "guideline": entry["summary"]["guideline"],
                "note": entry["summary"]["note"],
                "compliant": entry["summary"]["compliant"],
                "changed": entry["changed"],
                "digest": entry.get("digest", [])[:6],
            })
    plan = attach_videos(plan)
    payload = {
        "profile_id": profile["profile_id"],
        "profile": profile,
        "plan": plan,
        "original_plan": attach_videos(original) if original else None,
        "shown_round": best,
        "violations": violations,
        "summary": summary,
        "advice": advice.advice(violations, profile),
        "metrics": plan_metrics(plan),
        "seconds": round(seconds, 1),
        "rounds": rounds,
        "best_round": best,
        "repair_attempted": bool(history and len(history) > 1),
        "kept_original": bool(history and best == 0 and len(history) > 1),
    }
    return payload


# ----------------------------------------------------------------------- worker
def worker() -> None:
    while True:
        job_id, profiles, model, repair, critic, weeks, force = WORK.get()
        with JOBS_LOCK:
            job = JOBS[job_id]
        for index, profile in enumerate(profiles):
            if job.get("cancel"):
                break
            with JOBS_LOCK:
                job["current"] = profile.get("profile_id") or f"#{index + 1}"
                job["phase"] = f"generating ({index + 1}/{len(profiles)})"
            started = time.time()
            feas = rules_engine.feasibility(profile)
            if feas["level"] == "impossible" and not force:
                with JOBS_LOCK:
                    job["results"].append({
                        "profile_id": profile.get("profile_id", "?"),
                        "status": "infeasible",
                        "feasibility": feas,
                        "seconds": 0,
                    })
                    job["done"] = len(job["results"])
                continue
            try:
                result = pipeline.run(profile, model, repeat_idx=0,
                                      loop_enabled=repair,
                                      verbose=False, use_critic=critic,
                                      max_seconds=JOB_TIME_LIMIT,
                                      should_stop=lambda: job.get("cancel", False),
                                      weeks=weeks)
                history = result.get("history") or []
                best = pick_best(history) if history else 0
                chosen = history[best]["plan"] if history else result["plan"]
                payload = build_result(profile, chosen, time.time() - started,
                                       history=history, best=best,
                                       original=history[0]["plan"] if history else None)
                payload["repair_error"] = result.get("repair_error")
                payload["weeks_requested"] = weeks
                payload["status"] = "ok"
            except Exception as exc:                     # report, never crash the worker
                traceback.print_exc()
                payload = {
                    "profile_id": profile.get("profile_id", f"#{index + 1}"),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "seconds": round(time.time() - started, 1),
                }
            with JOBS_LOCK:
                job["results"].append(payload)
                job["done"] = len(job["results"])
        with JOBS_LOCK:
            job["status"] = "cancelled" if job.get("cancel") else "finished"
            job["phase"] = "cancelled" if job.get("cancel") else "done"
            job["finished_at"] = time.time()


threading.Thread(target=worker, daemon=True).start()


# ---------------------------------------------------------------------- handler
class Handler(BaseHTTPRequestHandler):
    server_version = "WorkoutAudit/1.0"

    def log_message(self, fmt, *args):                      # quieter logs
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    # -- helpers
    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode(),
                   "application/json; charset=utf-8")

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise ValueError("request too large")
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw or b"{}")

    # -- routes
    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path.startswith("/mediapipe/") or path in ("/pose_landmarker_lite.task",):
            name = path.lstrip("/")
            if "/" in name and not name.startswith("mediapipe/"):
                return self._send(404, b"not found", "text/plain")
            file = STATIC / name
            if not file.is_file() or not file.resolve().is_relative_to(STATIC.resolve()):
                return self._send(404, b"not found", "text/plain")
            ctype = {
                ".mjs": "text/javascript; charset=utf-8",
                ".js": "text/javascript; charset=utf-8",
                ".wasm": "application/wasm",
                ".task": "application/octet-stream",
            }.get(file.suffix.lower(), "application/octet-stream")
            return self._send(200, file.read_bytes(), ctype)
        if path in ("/", "/index.html"):
            return self._send(200, (STATIC / "index.html").read_bytes(),
                              "text/html; charset=utf-8")
        if path in ("/formcheck", "/formcheck.html"):
            return self._send(200, (STATIC / "formcheck.html").read_bytes(),
                              "text/html; charset=utf-8")
        if path == "/api/rules":
            rules = rules_engine.GUIDELINES["rules"]
            return self._json(200, {
                "total": len(rules),
                "verbatim": sorted(r["id"] for r in rules if r.get("evidence") == "verbatim"),
                "operational": sorted(r["id"] for r in rules if r.get("evidence") != "verbatim"),
            })
        if path == "/api/models":
            try:
                models = llm.available_models()
            except llm.LLMError as exc:
                return self._json(503, {"error": str(exc)})
            if llm.CLOUD_KEY:
                models = sorted(llm.CLOUD_MODELS) + models
            return self._json(200, {"models": models})
        if path.startswith("/api/jobs/"):
            job_id = path.rsplit("/", 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job is None:
                    return self._json(404, {"error": "unknown job"})
                snapshot = {k: v for k, v in job.items() if k != "queue"}
            return self._json(200, snapshot)
        return self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        if path.startswith("/api/jobs/") and path.endswith("/cancel"):
            job_id = path.split("/")[3]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job is None:
                    return self._json(404, {"error": "unknown job"})
                job["cancel"] = True
                job["phase"] = "cancelling"
            return self._json(200, {"ok": True})
        try:
            body = self._read_json()
        except (ValueError, json.JSONDecodeError) as exc:
            return self._json(400, {"error": f"bad JSON body: {exc}"})

        if path == "/api/jobs":
            return self._start_job(body)
        if path == "/api/validate":
            return self._validate(body)
        return self._json(404, {"error": "not found"})

    # -- job creation
    def _start_job(self, body: dict) -> None:
        raw = body.get("profiles")
        model = body.get("model") or "gemma4:26b"
        repair = body.get("repair", True)
        critic = body.get("critic", True)
        weeks = int(body.get("weeks", 3) or 3)
        force = bool(body.get("force"))
        if isinstance(raw, dict):
            raw = [raw]
        if not isinstance(raw, list) or not raw:
            return self._json(400, {"error": "profiles must be an object or a non-empty list"})

        try:
            installed = llm.available_models()
        except llm.LLMError as exc:
            return self._json(503, {"error": str(exc)})
        if llm.CLOUD_KEY:
            installed = sorted(llm.CLOUD_MODELS) + installed
        # tolerate a label suffix such as "qwen3.8:27b  (recommended)" coming from
        # an older cached copy of the page
        model = re.sub(r"\s*\(.*?\)\s*$", "", str(model)).strip() or model
        if model not in installed:
            return self._json(400, {
                "error": f"unknown model {model!r}",
                "installed": installed,
            })

        try:
            prepared = [schema_coerce(item, index) for index, item in enumerate(raw)]
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})

        job_id = uuid.uuid4().hex[:12]
        with JOBS_LOCK:
            JOBS[job_id] = {
                "id": job_id, "status": "running", "phase": "queued",
                "model": model, "total": len(prepared), "done": 0,
                "results": [], "current": None, "cancel": False,
                "created_at": time.time(),
            }
        WORK.put((job_id, prepared, model, repair, critic, weeks, force))
        return self._json(202, {"job_id": job_id, "total": len(prepared)})

    # -- rules-only check of a pasted plan (no model call)
    def _validate(self, body: dict) -> None:
        profile = body.get("profile")
        plan = body.get("plan")
        if not profile or not plan:
            return self._json(400, {"error": "need both profile and plan"})
        try:
            profile = schema_coerce(profile, 0)
            plan = schema.normalise(plan)
        except (ValueError, schema.PlanError) as exc:
            return self._json(400, {"error": str(exc)})
        try:
            return self._json(200, build_result(profile, plan, 0.0))
        except Exception as exc:
            return self._json(500, {"error": f"{type(exc).__name__}: {exc}"})


REQUIRED = {"age", "experience", "days_per_week", "session_minutes"}


def schema_coerce(item: dict, index: int) -> dict:
    """Validate one profile from the browser and fill the defaults."""
    if not isinstance(item, dict):
        raise ValueError(f"profile #{index + 1} is not an object")
    missing = REQUIRED - set(item)
    if missing:
        raise ValueError(f"profile #{index + 1} is missing {sorted(missing)}")
    probe = dict(item)
    probe.setdefault("profile_id", f"WEB{index + 1:02d}")
    probe.setdefault("equipment", ["bodyweight"])
    probe.setdefault("conditions", [])
    probe.setdefault("injuries", [])
    probe.setdefault("sex", "X")
    probe.setdefault("bmi", 25.0)
    probe.setdefault("goal", "general_health")
    probe.setdefault("focus", "balanced")
    probe.setdefault("population", "standard")

    # sanity clamp: the browser form already validates, this is the backstop
    try:
        probe["age"] = max(16, min(100, int(probe.get("age") or 30)))
        probe["days_per_week"] = max(1, min(7, int(probe.get("days_per_week") or 3)))
        probe["session_minutes"] = max(15, min(180, int(probe.get("session_minutes") or 45)))
    except (TypeError, ValueError):
        raise ValueError(f"profile #{index + 1}: age/days/session_minutes must be numbers")
    if probe.get("experience") not in ("beginner", "intermediate", "advanced"):
        probe["experience"] = "beginner"
    if probe.get("goal") not in ("fat_loss", "strength", "general_health"):
        probe["goal"] = "general_health"
    if probe.get("focus") not in ("balanced", "upper", "lower"):
        probe["focus"] = "balanced"
    for key in ("equipment", "conditions", "injuries"):
        if not isinstance(probe.get(key), list):
            probe[key] = []
    return probe


def lan_ip() -> str:
    """This machine's address on the local network, for phone testing."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("8.8.8.8", 80))
        return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        probe.close()


def self_signed(cert_dir: pathlib.Path, address: str) -> tuple[pathlib.Path, pathlib.Path]:
    """A throwaway certificate, because phones refuse camera access over plain HTTP."""
    cert, key = cert_dir / "dev.crt", cert_dir / "dev.key"
    if cert.exists() and key.exists():
        return cert, key
    cert_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
         "-keyout", str(key), "-out", str(cert), "-days", "365",
         "-subj", "/CN=workout-audit",
         "-addext", f"subjectAltName=IP:{address},IP:127.0.0.1,DNS:localhost"],
        check=True, capture_output=True)
    return cert, key


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--lan", action="store_true",
                    help="listen on all interfaces so a phone on the same Wi-Fi can connect")
    ap.add_argument("--https", action="store_true",
                    help="serve a self-signed certificate; required for phone camera access")
    args = ap.parse_args()
    if args.lan:
        args.host = "0.0.0.0"
    try:
        models = llm.available_models()
    except llm.LLMError as exc:
        print(f"warning: {exc}\n(generation will fail until Ollama is running)",
              file=sys.stderr)
        models = []
    if models:
        print(f"ollama models: {', '.join(models)}", file=sys.stderr)
    server = ThreadingHTTPServer((args.host, args.port), Handler)

    scheme = "http"
    address = lan_ip() if args.lan else args.host
    if args.https:
        cert, key = self_signed(pathlib.Path(__file__).resolve().parent / "certs", address)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        scheme = "https"

    print(f"serving {scheme}://{address}:{args.port}", file=sys.stderr, flush=True)
    if args.lan:
        print(f"  phone: open {scheme}://{address}:{args.port} on the same Wi-Fi",
              file=sys.stderr, flush=True)
        if args.https:
            print("  first visit shows a certificate warning: accept it (Advanced -> Proceed)",
                  file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
