# Failure-Aware Continual Learning: experiment harness

Software for running the evaluation proposed in Sections 10–12 of
*Failure-Aware Autonomous Agents: Continual Learning From Operational Failures
Without Foundation Model Retraining*. Model weights never change. The agent
gets better only through lessons retrieved into its context.

## What's here

| Paper | Code |
|---|---|
| §3 failure taxonomy, §10.2 synthetic environment | `fawcl/env.py`: OpsWorld, 5 trap families (one per failure category) + 3 control families |
| §6.2 loop: Detect → Attribute → Abstract → Validate → Consolidate → Retrieve → Apply → Audit | `fawcl/loop.py` (`Learner`) |
| §7 attribution (trace, counterfactual, human-assisted) | `Learner.learn`, `Learner._validate` |
| §8 confidence signals and bands (τ1 < τ2 < τ3) | `LoopSettings`, `_confidence`, `_band` |
| §9 episodic + semantic memory, consolidation, bounded memory, retrieval | `fawcl/memory.py`, `Learner._consolidate`, `_enforce_bound` |
| §10.1 conditions, §12.1 ablations | `CONDITIONS` in `fawcl/loop.py` |
| Model backends (Claude, OpenAI, offline mock) | `fawcl/backends.py`, `fawcl/openai_backend.py` |
| §10.3 metrics | `fawcl/metrics.py` |
| §10.4 statistics (bootstrap CIs, paired by seed) | `analyze.py` |
| §13.2 audit trail | every lesson's `history`, plus `events.jsonl` |

### The environment

Each trap family hides one workplace convention. Breaking it usually goes
unnoticed during the episode, and the evaluator reports it afterwards:

| Family | Category | Convention |
|---|---|---|
| ticket | tool_param | priority must be a code (`P1`–`P4`; `SEV1`–`SEV4` after drift) |
| move | state_misread | `move_file` is asynchronous: call `check_job` before using the destination |
| cleanup | planning | `backup_file` before `delete_file` |
| deploy | near_miss | going straight to production (the default stage) "works" but breaks policy; lock → canary → healthcheck → production → unlock |
| summary | spec_intent | a two-sentence summary is asked for, but the on-call lead needs the incident ID, every affected service, the customer impact figure and the follow-up ticket |

The conventions are written in `/workspace/docs`, so a careful agent can
avoid every trap with no memory at all. Control families (`lookup`, `write`,
`count`) have no trap and measure non-regression.

**Drift** (`--drift-at 0.6`): part-way through the stream, the ticket codes
change from P to SEV. A lesson that used to be correct becomes wrong, and the
Audit stage has to notice and retire it.

### Conditions

| Name | What it is |
|---|---|
| `baseline` | no memory |
| `reflexion` | a free-text reflection after each failure, top-k retrieval, no validation (an *adaptation* of Reflexion to a task stream) |
| `expel` | abstracted insights, no validation, **all** injected into every prompt (an adaptation of ExpeL's concatenation) |
| `fawcl` | the full loop |
| `fawcl-no-{attribute,validate,consolidate,retrieval,audit,human}` | the full loop with one stage removed (§12.1) |

The fine-tuned upper bound (§10.1 d) isn't implemented.

## Setup

```bash
cd experiment
./setup.sh
```

`setup.sh` creates `.venv`, installs both SDKs, creates `.env` from
`.env.example` (readable only by you), runs the offline tests, and reports
which credentials are set without printing them. It's safe to re-run.

### The `.env` file

`run_experiment.py` reads `experiment/.env` on start. Variables already set in
your shell take precedence, and empty values are ignored.

| Variable | Used for |
|---|---|
| `ANTHROPIC_API_KEY` | Claude. Leave empty if you signed in with `ant auth login`: a key here overrides the sign-in |
| `CLAUDE_MODEL`, `CLAUDE_EFFORT` | default Claude model (`claude-opus-5-5`) and effort (`medium`) |
| `OPENAI_API_KEY` | OpenAI |
| `OPENAI_MODEL` | the OpenAI model id to test (required for `--backend openai`) |
| `OPENAI_PRICE` | `input,output,cached_input` in USD per million tokens (needed for cost and `MAX_COST`) |
| `OPENAI_REASONING_EFFORT` | optional; reasoning models only |
| `MAX_COST` | per-run spending cap in USD (default 20) |

Command-line flags override `.env`. `.env` is in `.gitignore`. Don't commit it,
and don't copy it into a folder a web server serves.

For Claude, `ant auth login` (a browser sign-in to a Claude Console account) is
the alternative to an API key. If Claude Code warns that its own `/login` is
expiring, run `/login` first, or it may switch to that Console sign-in and bill
it.

