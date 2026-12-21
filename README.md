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
| `reflexion-review`, `expel-review` | the same, but also given the reviewer's explanation (`Outcome.detail`) on every failure |
| `fawcl` | the full loop |
| `fawcl-no-{attribute,validate,consolidate,retrieval,audit,human}` | the full loop with one stage removed (§12.1) |

The fine-tuned upper bound (§10.1 d) isn't implemented.

**Comparing against the baselines fairly.** `fawcl` consults a simulated
reviewer, whose explanation says exactly what was wrong (the missing summary
facts, the skipped deploy step). Plain `reflexion` and `expel` only see the
coarse evaluator feedback. On the gpt-4.1 pilot most of `fawcl`'s lead came
from that: 0.95 test success with the reviewer, 0.50 without
(`fawcl-no-human`). The `-review` variants give the baselines the reviewer's
explanation on *every* failure, which is more reviewer input than `fawcl`
gets (only spec/intent, low-confidence and near-miss failures). Compare
`fawcl` with the `-review` variants, and `fawcl-no-human` with the plain ones.
`human_reviews` in `summary.json` counts how often each condition used the
reviewer.

## Setup

```bash
./setup.sh
```

`setup.sh` creates `.venv`, installs both SDKs, creates `.env` from
`.env.example` (readable only by you), runs the offline tests, and reports
which credentials are set without printing them. It's safe to re-run.

### The `.env` file

`run_experiment.py` reads `.env` on start. Variables already set in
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

## Running

```bash
# 1. offline tests (no network)
.venv/bin/python -m unittest discover -s tests -v

# 2. free plumbing check on the mock backend
.venv/bin/python run_experiment.py --backend mock --preset pilot

# 3. episode counts and a rough price, no API calls
.venv/bin/python run_experiment.py --backend claude --preset pilot --estimate

# 4. a real, capped run; start with smoke to measure the actual cost per episode
.venv/bin/python run_experiment.py --backend claude --preset smoke --max-cost 20
.venv/bin/python analyze.py runs/claude-opus-5-5
```

Presets: `smoke` (1 seed, 2 conditions, 15 tasks), `pilot` (2 seeds, 5
conditions, 40 tasks), `full` (5 seeds, every condition, 100 tasks, drift).
`--conditions`, `--seeds`, `--n-train`, `--drift-at`, `--k-validate`,
`--model` and `--effort` override them. `--max-cost` stops a run cleanly once
its estimated spend passes the cap. The run is then marked incomplete in
`summary.json` and `results.md`. `--total-budget` caps the whole command,
shared across every condition and seed.

Safeguards against paying twice or for nothing:

- **Pre-flight call.** Before a real run, one tiny API call checks the key,
  the model and the balance. If it fails, the command prints why and stops
  before creating any run folder.
- **Finished runs are reused.** A run whose folder already holds a complete
  result made with the same settings and the same code is skipped at no cost.
  "Same code" means the behavior files (`env.py`, `loop.py`, `memory.py`,
  `backends.py`, `openai_backend.py`, `runner.py`) are unchanged. Editing the
  analysis or the estimator doesn't invalidate anything. `--rerun` forces a
  fresh run.
- **Nothing is mixed or deleted.** A run folder that's unfinished, or was made
  with other settings or code, is moved to `superseded/` before the new run
  starts. `analyze.py` ignores it.
- **Out of credit stops the run** at the first refused call, rather than
  logging every later episode as an error.

Runs made before these safeguards (the 2026-12 pilots) carry no code
fingerprint, so they're never reused automatically. To add conditions next to
them, list only the new conditions and seeds in the command, or the old runs
will be moved aside and paid for again.

The default model is `claude-opus-5-5` at effort `medium`, used for both the
agent and the learning layer.

### Running on OpenAI models

```bash
.venv/bin/python run_experiment.py --backend openai --model <model-id> \
    --price <input>,<output>,<cached_input> --preset smoke --max-cost 20
```

- `--model` is required, because the harness doesn't assume which OpenAI model
  is current.
- `--price` takes the model's current USD prices per million tokens. Without
  it, tokens are still logged but cost is unknown, and `--max-cost` is
  refused.
- `--reasoning-effort low|medium|high|...` is sent only when you give it.
  Models without reasoning reject it.
- Results go to `runs/<model-id>/`, so Claude and OpenAI runs sit side by side.
  Run `analyze.py` on each folder.

Both providers get word-for-word the same system prompt, task message, tools,
learning-layer prompts and JSON schemas (see the shared functions at the top
of `fawcl/backends.py`). The agent and the learning layer always use the same
provider within a run. What can't be matched exactly is saved in each run's
`config.json` under `backend`:

| | Claude | OpenAI |
|---|---|---|
| API | Messages | Chat Completions |
| Reasoning depth | `output_config.effort` (thinking always on for Opus 5.5) | `reasoning_effort`, optional |
| Structured output | `output_config.format` json_schema | `response_format` json_schema, `strict: true` |
| Prompt caching | `cache_control` (automatic) | automatic |
| Tool errors | `is_error: true` on the result | error text only (`E_PATH: ...`, `ENOENT: ...`) |

Cost accounting counts cached input separately for both providers.

`--estimate` prints the planned episodes and their cost without calling any
API. It reads earlier completed runs of the same model under `runs/` (and
`--out`) and uses their measured tokens per episode, per condition, their
failure rates and their learning-layer tokens per lesson. It shows an expected
cost and an upper bound that assumes every trap task fails once. On the
gpt-4.1 pilot it estimated $5.71 against $5.56 actually spent. For a model with
no earlier runs, it falls back to token counts measured on gpt-4.1 and says
so. Models that think before answering, like Claude Opus 5.5, use many more
output tokens, so run the smoke preset on them first and estimate again.

### The mock backend is not evidence

`--backend mock` is a rule-based stand-in that reacts to keywords in lessons.
It exists so you can test the whole pipeline for free. It was built to respond
to lessons, so its numbers say nothing about the paper's claims. `analyze.py`
labels mock results as such.

## Outputs (per `runs/<model>/<condition>/seed<k>/`)

- `episodes.jsonl`: every episode: phase (train / test / regress / validate), outcome, the lessons injected, and the full tool trace
- `events.jsonl`: lessons stored, discarded and retired, contradictions, drift, checkpoints, API errors
- `episodic.jsonl`: the episodic store (failed training episodes)
- `memory.json`: final semantic memory, with each lesson's signals, provenance and history
- `summary.json`: the §10.3 metrics and the cost broken down by role
- `validation.jsonl`: every validation and counterfactual episode, with the candidate lesson and full trace, so a rejected lesson can be audited
- `analyze.py` writes `results.md` and `results.csv` across seeds

## Where the code departs from the paper, and why

These were decisions I had to make to get running code. Several are worth
writing back into the paper.

1. **Validation uses lift, not raw held-out success.** Each candidate is run on
   *k* similar held-out tasks, both with and without it. In early runs, raw
   held-out success let useless lessons through, because the other lessons
   already in context made the task pass anyway. `require_lift=True` discards
   a candidate unless success with it beats success without it. Set it to
   `False` to use only the paper's composite score.
2. **Weights and thresholds are placeholders**: equal weights, τ = (0.35, 0.55,
   0.75). With equal weights, recency and source reliability alone push a
   lesson with no effect to about 0.5, which is above τ1. Every raw signal is
   logged, so the weights can be fitted afterwards (see §8.2). `analyze.py`
   reports Spearman ρ between confidence when a lesson was stored and how
   reliable it later proved.
3. **The drift penalty is targeted.** A lesson is marked as drifted only when a
   failure after an environment change implicates it. Penalizing every older
   lesson after any change demoted lessons that were still correct.
4. **"Low-stakes" is defined by task family.** `cleanup` and `deploy` are high
   stakes. Provisional lessons are never shown on high-stakes tasks (§8.3).
5. **Simulated human review.** The reviewer is consulted for spec/intent
   failures, low-confidence diagnoses (below 0.5) and near misses. Its detailed
   explanation (`Outcome.detail`) goes to both the diagnosis step and the
   lesson writer. Near misses were added, and the explanation was passed to the
   lesson writer, after the gpt-4.1 pilot. Without them, deploy lessons
   described only the step the agent missed, and agents following them dropped
   steps they had done right. Contradictions are settled by re-testing both
   lessons. All of these count toward `human_reviews`. Turn this off with
   `fawcl-no-human`.
6. **Retrieval is BM25, not embeddings.** It's deterministic and needs no
   second API. Replace `memory.BM25` to match Voyager and ExpeL.
7. **Counterfactual re-execution re-runs the whole task** with the candidate
   lesson rather than resuming from a mid-episode checkpoint.
8. **Server-side refusal fallbacks are off on purpose.** A silent switch to
   another model would confound the comparison. Refusals (and OpenAI content
   filter stops) are logged instead.
9. **Not implemented:** multi-agent coordination failures (§3.5), adversarial
   or poisoned failure signals (§12.2), the fine-tuned upper bound, and
   leave-one-out regression checks inside Audit (Audit relies on attribution
   naming the lessons that misled the agent).

### Trap difficulty (calibrated on gpt-4.1, 2026-12-20)

Every trap is described in the workspace docs, so a careful agent can avoid it.
The first versions of `deploy` and `summary` never tripped gpt-4.1, so those two
families could show no learning. Both were made harder, then probed on 6 tasks
each, with and without the correct lesson:

| Family | Failures without lesson | Failures with lesson |
|---|---|---|
| deploy (canary stage) | 5/6 | 0/6 |
| summary (two sentences, four required facts) | 6/6 | 0/6 |

Recheck this for each new model: a trap a model never falls into measures
nothing, and one it can't solve even with the lesson measures nothing either.
