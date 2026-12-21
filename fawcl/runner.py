"""Runs one (condition, seed) through the experimental protocol of paper §10.

Protocol
  * A seeded stream of training tasks (trap + control families) is processed
    in order. The learner may learn after each one.
  * Every `eval_every` tasks (and at t=0 and the end) memory is frozen and two
    fixed sets are run:
      test set       unseen variants of the trap families  -> forward transfer
      regression set control families                      -> backward transfer
  * Optional drift switches the environment to v2 part-way through.
Everything is written to the run directory so metrics can be recomputed.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .backends import LearnerRefusal
from .env import CONTROL_FAMILIES, TRAP_FAMILIES, Task, make_task
from .ledger import BudgetExceeded, Ledger
from .loop import CONDITIONS, Learner, LoopSettings
from .memory import EpisodicMemory, SemanticMemory
from . import metrics


@dataclass
class RunConfig:
    n_train: int = 60
    control_share: float = 0.2
    eval_every: int = 20
    test_per_family: int = 3
    regress_per_family: int = 3
    val_per_family: int = 8
    audit_every: int = 10
    drift_at: float | None = None          # fraction of the stream at which v2 starts, e.g. 0.6
    settings: LoopSettings = field(default_factory=LoopSettings)


def task_seed(run_seed: int, split: str, family: str, i: int) -> int:
    h = hashlib.sha256(f"{run_seed}|{split}|{family}|{i}".encode()).hexdigest()
    return int(h[:12], 16)


def build_pools(run_seed: int, cfg: RunConfig) -> dict[str, list[Task]]:
    rng = random.Random(run_seed)
    n_control = round(cfg.n_train * cfg.control_share)
    fams = [TRAP_FAMILIES[i % len(TRAP_FAMILIES)] for i in range(cfg.n_train - n_control)] + \
           [CONTROL_FAMILIES[i % len(CONTROL_FAMILIES)] for i in range(n_control)]
    rng.shuffle(fams)
    counter: dict[str, int] = {}
    train = []
    for f in fams:
        i = counter[f] = counter.get(f, -1) + 1
        train.append(make_task(f, task_seed(run_seed, "train", f, i), f"train-{f}-{i}"))

    def split(name, families, n):
        return [make_task(f, task_seed(run_seed, name, f, i), f"{name}-{f}-{i}") for f in families for i in range(n)]

    return {"train": train,
            "validation": split("val", TRAP_FAMILIES + CONTROL_FAMILIES, cfg.val_per_family),
            "test": split("test", TRAP_FAMILIES, cfg.test_per_family),
            "regression": split("regress", CONTROL_FAMILIES, cfg.regress_per_family)}


def _out_of_credit(e: Exception) -> bool:
    """OpenAI reports an empty balance as a 429 with code insufficient_quota."""
    code = getattr(e, "code", None)
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        code = code or body.get("code") or (body.get("error") or {}).get("code")
    text = str(e).lower()
    return code == "insufficient_quota" or "no credits" in text or "insufficient_quota" in text or \
        "credit balance" in text


def _fatal_api_error(e: Exception) -> bool | None:
    """True: stop the run (configuration problem). False: transient, skip the episode. None: not an API error."""
    import importlib

    for name in ("anthropic", "openai"):        # both SDKs expose the same error class names
        try:
            sdk = importlib.import_module(name)
        except ImportError:
            continue
        if isinstance(e, (sdk.AuthenticationError, sdk.PermissionDeniedError, sdk.NotFoundError, sdk.BadRequestError)):
            return True
        if isinstance(e, sdk.RateLimitError) and _out_of_credit(e):
            return True                          # retrying can't help; every later episode would be lost
        if isinstance(e, (sdk.APIStatusError, sdk.APIConnectionError)):
            return False
    return None


# Files whose changes alter what a run does. A finished run is reused only if these are unchanged.
_BEHAVIOR_FILES = ("env.py", "loop.py", "memory.py", "backends.py", "openai_backend.py", "runner.py")
OUTPUT_FILES = ("config.json", "summary.json", "memory.json", "episodes.jsonl", "events.jsonl",
                "episodic.jsonl", "validation.jsonl")


def code_hash() -> str:
    import hashlib
    h = hashlib.sha256()
    for name in _BEHAVIOR_FILES:
        h.update(name.encode() + (Path(__file__).parent / name).read_bytes())
    return h.hexdigest()[:16]


def run_config(condition: str, seed: int, backend, ledger: Ledger, cfg: RunConfig) -> dict:
    """What config.json records; two runs with equal configs are interchangeable."""
    return json.loads(json.dumps(
        {"condition": asdict(CONDITIONS[condition]), "seed": seed, "run": asdict(cfg), "model": ledger.model,
         "backend": backend.settings() if hasattr(backend, "settings") else None, "code": code_hash()},
        default=str))


def finished_run(out_dir: Path, config: dict) -> dict | None:
    """The summary of a complete run in out_dir with exactly this config, else None."""
    try:
        old_cfg = json.loads((out_dir / "config.json").read_text())
        summary = json.loads((out_dir / "summary.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return summary if summary.get("status") == "complete" and old_cfg == config else None


def run_one(condition: str, seed: int, backend, ledger: Ledger, cfg: RunConfig, out_dir: Path) -> dict:
    cond = CONDITIONS[condition]
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in OUTPUT_FILES:                       # never mix files from an earlier run into this one
        (out_dir / f).unlink(missing_ok=True)
    (out_dir / "config.json").write_text(json.dumps(run_config(condition, seed, backend, ledger, cfg), indent=2))

    pools = build_pools(seed, cfg)
    mem = SemanticMemory()
    episodic = EpisodicMemory(out_dir / "episodic.jsonl")
    ev_f = open(out_dir / "events.jsonl", "a")
    ep_f = open(out_dir / "episodes.jsonl", "a")

    def log(kind, **rec):
        ev_f.write(json.dumps({"kind": kind, **rec}, default=str) + "\n")
        ev_f.flush()

    learner = Learner(cond, cfg.settings, backend, mem, pools["validation"], log)
    learner.after_run = ledger.check_budget      # every episode, including validation and checkpoints
    val_f = open(out_dir / "validation.jsonl", "a")

    def _log_learning_episode(role, task, lessons, trace, outcome):
        # one line per validation / counterfactual episode, so rejected lessons can be audited
        val_f.write(json.dumps({"role": role, "task_id": task.task_id, "family": task.family,
                                "lessons": [l.id for l in lessons],
                                "candidate": next((l.text for l in lessons if l.id == "CAND"), None),
                                **outcome.to_dict(), "failure": outcome.is_failure,
                                "trace": trace.to_dict()}, default=str) + "\n")
        val_f.flush()
    learner.on_learning_episode = _log_learning_episode
    drift_t = int(cfg.n_train * cfg.drift_at) if cfg.drift_at else None
    status, started, n_ep = "complete", time.time(), 0

    def episode(task: Task, phase: str, t: int, learn: bool):
        nonlocal n_ep
        n_ep += 1
        eid = f"{phase}-{t}-{task.task_id}-{n_ep}"
        lessons = learner.retrieve(task)
        role = "agent:train" if learn else "agent:eval"
        try:
            trace, outcome = learner.run(task, lessons, role)
        except Exception as e:  # noqa: BLE001 - classified below
            fatal = _fatal_api_error(e)
            if fatal is None or fatal:
                raise
            log("api_error", t=t, task=task.task_id, error=repr(e))
            ep_f.write(json.dumps({"episode_id": eid, "phase": phase, "t": t, "task_id": task.task_id,
                                   "family": task.family, "errored": True}) + "\n")
            return
        rec = {"episode_id": eid, "phase": phase, "t": t, "task_id": task.task_id, "family": task.family,
               "category": task.category, "stakes": task.stakes, "version": learner.version,
               "lessons": [l.id for l in lessons], "lesson_status": [l.status for l in lessons],
               "lesson_origin": [l.origin_family for l in lessons], **outcome.to_dict(),
               "failure": outcome.is_failure, "n_steps": len(trace.steps), "turns": trace.turns,
               "refused": trace.refused, "step_limit": trace.hit_step_limit, "errored": False,
               "trace": trace.to_dict()}
        ep_f.write(json.dumps(rec, default=str) + "\n")
        ep_f.flush()
        if learn:
            learner.note_injection(lessons, task, outcome, t)
            if outcome.is_failure:
                episodic.add({**rec, "task": task.to_dict()})
            try:
                learner.learn(task, trace, outcome, lessons, t, eid)
            except LearnerRefusal as e:
                log("learner_refusal", t=t, stage=str(e))
            except Exception as e:  # noqa: BLE001
                fatal = _fatal_api_error(e)
                if fatal is None or fatal:
                    raise
                log("api_error", t=t, stage="learn", error=repr(e))

    def checkpoint(t: int):
        for task in pools["test"]:
            episode(task, "test", t, learn=False)
        for task in pools["regression"]:
            episode(task, "regress", t, learn=False)
        log("checkpoint", t=t, active=len(mem.active()), stored=len(mem.lessons),
            cost=round(ledger.cost(), 4))

    try:
        checkpoint(0)
        for t, task in enumerate(pools["train"], start=1):
            if drift_t is not None and t == drift_t:
                learner.set_version("v2", t)
            episode(task, "train", t, learn=True)
            if t % cfg.audit_every == 0:
                learner.audit(t)
            if t % cfg.eval_every == 0 and t != cfg.n_train:
                checkpoint(t)
            ledger.check_budget()
        checkpoint(cfg.n_train)
    except BudgetExceeded as e:
        status = f"stopped: {e}"
    finally:
        ev_f.close()
        ep_f.close()
        val_f.close()

    (out_dir / "memory.json").write_text(json.dumps(mem.snapshot(), indent=2, default=str))
    summary = metrics.summarize(out_dir, cfg)
    summary.update({"condition": condition, "seed": seed, "status": status, "learner_counts": learner.counts,
                    "cost": ledger.to_dict(), "wall_seconds": round(time.time() - started, 1)})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
