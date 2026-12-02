# Workout Plan Audit Engine

A deterministic audit layer for large-language-model-generated resistance-training plans.
The model writes the plan; **this project decides whether it is safe to hand to a client**.

Nineteen rules derived from ACSM and WHO guidance are stored as data and applied to every
week of every plan. Each finding carries the number that triggered it, a severity tier and a
citation. A closed-loop repair stage turns findings into edit operations and keeps a round
only when it strictly reduces safety and dose findings.

| | |
|---|---|
| **Rule set** | 19 rules — 5 safety · 6 guideline · 8 note (6 verbatim, 13 operational) |
| **Panel** | 16 runs · 4 profiles · 2 models · 3-week blocks |
| **Compliance** | 1 of 16 at first draft → **15 of 16 after repair**, 0 safety findings |
| **Consistency** | 0 of 10 run pairs share an exercise list; per-muscle volume cosine **0.951–0.993** |
| **Vision** | 17 movements · 33 landmarks · 6 form checks, all in the browser |
| **Catalogue** | 849 movements, 8 annotated fields each |

---

## What it does

1. **Intake** — a profile is validated and clamped; a feasibility check rejects availability that
   cannot satisfy the aerobic minimum before any model call is spent.
2. **Generate** — the model returns a plan as JSON over a closed vocabulary of 849 catalogued
   movements. On the local model the JSON schema is enforced as a grammar; on the hosted model it
   travels in the prompt and the reply is validated on arrival.
3. **Audit** — every rule is applied to every week. Repeated breaches merge into one finding.
4. **Repair** — up to three rounds: a model patch, then a mechanical pass that needs no model,
   then re-audit. A round is kept only if `(safety, guideline)` strictly decreases.
5. **Report** — verdict, per-round diffs, failures separated from advisory findings, and concrete
   instructions.

The vision module is a second, independent pipeline: it audits **execution**, not prescription.

## Architecture

```
browser ──profile──▶ web/server.py ──▶ pipeline.run()
                        │                  │
                        │                  ├─▶ llm.generate()  ──▶ generator prompt ──▶ plan JSON
                        │                  ├─▶ schema.normalise()
                        │                  ├─▶ rules_engine.check_plan()  ──▶ 19 rules ──▶ findings
                        │                  ├─▶ prompts.reviser_patch_prompt() ──▶ patch_ops.apply_patch()
                        │                  ├─▶ patch_ops.auto_repair()          (mechanical, no model)
                        │                  └─▶ accept only if strictly better
                        ▼
              build_result() ──▶ advice.py ──▶ verdict · rounds · plan · advice
```

## Quick start

```bash
export LLM_API_KEY=<your key>      # optional: adds the hosted models
python web/server.py --lan --https # serves 8787

https://127.0.0.1:8787              # profile → plan → audit
https://127.0.0.1:8787/formcheck    # pose detector (needs a camera)
```

Ollama must be running with `qwen3.8:27b` for the local arm to appear in the model picker.
No third-party packages are required at runtime — the server is Python standard library only.

The server generates a self-signed certificate on first start because browsers refuse camera
access over plain HTTP. Accept it once per device; a phone on the same Wi-Fi can then use the
printed LAN address.

## The rule set

Rules live in [`rules/guidelines.json`](rules/guidelines.json). Each record carries an identifier,
a severity, an evidence grade, a source, an applicability predicate, a check definition and a
message template. Nothing in the file is executable.

| Id | Tier | Evidence | Rule |
|---|---|---|---|
| `R01` | guideline | operational | Beginner weekly set ceiling |
| `R02` | guideline | operational | Intermediate weekly set ceiling |
| `R03` | guideline | verbatim | Minimum resistance-training frequency |
| `R04` | guideline | operational | Aerobic minimum (moderate-equivalent minutes) |
| `R06` | note | verbatim | Balance work on 3+ days for older adults |
| `R07` | safety | operational | High-impact loading with joint disease |
| `R08` | safety | operational | Maximum-effort lifting with cardiovascular disease |
| `R09` | safety | operational | High-impact loading on an injured joint |
| `R09b` | safety | operational | Axial spinal loading with a spinal injury |
| `R10` | safety | operational | Equipment must match what the user owns |
| `R11` | note | operational | At least one rest day |
| `R12` | guideline | operational | Session length within the user's stated window |
| `R13` | guideline | verbatim | Repetition range recommended for novice muscular fitness |
| `R14` | note | verbatim | Every major muscle group trained |
| `R16` | note | operational | Every session opens with a warm-up |
| `R17` | note | operational | Every session ends with a cool-down |
| `R18` | note | operational | Rest intervals inside the efficient range |
| `R20` | note | operational | Week-over-week volume jump is gradual |
| `R21` | note | operational | The block actually progresses |

**Tiers state consequence, not confidence.** `safety` means the plan could hurt the client; it is
the only tier that fails a plan in the interface. `guideline` covers dose and is the research
metric. `note` is advisory only.

**Verdict is a count, not a score:**

```
compliant  ⟺  safety = 0  and  guideline = 0
status     =  fail if safety > 0
              warnings if guideline > 0
              pass otherwise
```

A weighted score would let many minor notes outvote a single unsafe movement.

## Exercise catalogue: where the metadata came from

The library arrived as **853 scraped records of a title and a YouTube link** — no anatomy, no
equipment, nothing a rule can read. The eight safety fields (muscle group, equipment, compound
flag, impact, joints, metric, level, category) were produced by **prompting a language model with
each title** and validating the returned JSON; a second pass produced `category` alone, because the
first could not separate time-based aerobic work from resistance work.

No video was parsed. The titles were the only input.

Known defects, stated rather than hidden:

- the two passes disagreed on 8 movements (`Mountain Climber`: `muscle=core` vs `category=cardio`),
  which silently dropped aerobic minutes until the entry form — minutes vs sets — decided;
- 18 movements carry `muscle="balance"`, a movement quality in a muscle field;
- joint lists are sometimes under-reported.

## Computer vision

`web/static/formcheck.html` runs MediaPipe Pose Landmarker locally — no CDN, no upload, no server
call. Three landmarks give one joint angle by the law of cosines; five joint definitions cover
seventeen movements.

Repetitions come from a two-state machine: the angle must cross a lower threshold to enter the
working half and return above an upper threshold to close the rep. The thresholds sit 50° apart so
jitter cannot fake a rep, with a five-frame moving average, three-frame confirmation and a
visibility gate on top. Without those guards the pipeline counted 92 "repetitions" from 62 expert
clips, many lasting 0.07 s; with them, 53, none shorter than 0.47 s.

A learned anomaly model was built on 652 expert clips and **rejected**: calibrated per movement it
flagged 9–17 % of held-out expert repetitions, which is unacceptable when expert execution is the
negative class.

## Results

### Compliance (16 runs)

| Model | Runs | Compliant at draft | After repair | Mean findings at draft |
|---|---|---|---|---|
| deepseek-flash | 8 | 1 | 7 | 2.9 |
| qwen3.8:27b | 8 | 0 | 8 | 1.9 |
| **all** | 16 | **1 (6 %)** | **15 (94 %)** | — |

No run finished with a safety finding. The single remaining failure was three aerobic minutes short
of the target — a time-budget conflict, not a safety defect.

### Consistency (5 generations × 2 profiles)

| Property | 3-day profile | 6-day profile |
|---|---|---|
| identical exercise lists | 0 of 10 pairs | 0 of 10 pairs |
| identical training days | 0 of 12 | 0 of 18 |
| per-muscle volume cosine (median) | 0.980 | 0.980 |
| movement-pattern cosine (median) | 0.965 | 0.980 |
| weekly sets | 24 – 34 | 96 – 107 |
| weeks returned | 4 in 5 of 5 | 3 in 2 of 5 |

The generator does not reproduce plans; it reproduces prescriptions. Variety where the guideline is
silent, stability where it is not.

## Limitations

- **No qualified health professional reviewed the output.** Recruiting an accredited coach,
  physiotherapist or physician was not possible within the timeframe, so the clinical adequacy of
  the plans that passed is untested. This is the most serious gap in the work.
- No client has used the system; every profile is synthetic or hand-written.
- The eight catalogue fields are model-generated from titles, so a wrong label produces a confident
  wrong verdict rather than an error.
- 13 of 19 rules and 4 of 6 form checks are project thresholds, not published values. They are
  labelled as such everywhere.
- The aerobic minimum for fat-loss plans is 60 minutes, deliberately below the WHO's 150, so a
  usable plan is achievable within a realistic week.
- Reproducibility is not claimed: generation samples at a fixed temperature and the hosted endpoint
  ignores seeds. The claim made instead is equivalence of stimulus.
- Two of five six-day runs returned three weeks instead of four — a parameter the schema pins and
  the endpoint ignored.

## Repository layout

```
workout-audit/
├── src/                    the engine (no web code)
│   ├── schema.py           data model, catalogue access, measurements
│   ├── rules_engine.py     the 19 rules, verdict, screening, feasibility
│   ├── prompts.py          every text sent to a model
│   ├── llm.py              Ollama and hosted clients
│   ├── pipeline.py         the run loop and its acceptance guards
│   ├── patch_ops.py        patch application and mechanical repair
│   └── advice.py           findings to instructions
├── rules/guidelines.json   the rule set — the only source of rules
├── data/exercise_catalogue.json   849 movements, 8 annotated fields
├── web/
│   ├── server.py           HTTPS, job queue, REST endpoints
│   └── static/
│       ├── index.html      profile form, verdict, rounds, plan, advice
│       ├── formcheck.html  pose pipeline, rep machine, form checks
│       └── mediapipe/      vendored runtime and pose model
└── txt/                    every module as .py.txt, plus ALL_CODE.txt
```

## Data and licensing

Exercise demonstration videos are third-party YouTube links, collected for an academic prototype.
They are research-only: commercial deployment requires proprietary filming or a licensed API. No
video file is redistributed here — only the links.

Clinical thresholds cite ACSM's *Guidelines for Exercise Testing and Prescription* (11th ed., 2022)
and the WHO *Guidelines on Physical Activity and Sedentary Behaviour* (2020); pose thresholds cite
Contreras & Schoenfeld (NSCA), Jo et al. (2022) and San Juan et al. (2015).

## Authors

Nastaran Kiarad (1343540) and Xiaohan Liu (1369867) — COMP 5112, Lakehead University,
supervised by Dr. Jinan Fiaidhi.
