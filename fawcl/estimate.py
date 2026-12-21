"""Cost estimate for a planned run, from token counts.

Uses measurements from earlier completed runs of the same model when there are
any (summary.json files under the given folders); otherwise falls back to the
defaults below and says so. Prints an expected cost and an upper bound.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .loop import CONDITIONS

# Defaults, measured on the gpt-4.1 pilot (2026-12-21). Models that think or
# reason before answering (e.g. Claude Opus 5.5) use far more output tokens:
# run the smoke preset on them first so the estimate can use their own numbers.
DEFAULT_EPISODE = {"input": 2200, "cached": 100, "output": 130}
DEFAULT_LEARN = {"fawcl": {"input": 1750, "output": 250},       # attribute + abstract (+ compare)
                 "expel": {"input": 700, "output": 150},
                 "reflexion": {"input": 350, "output": 150},
                 "none": {"input": 0, "output": 0}}
DEFAULT_FAIL = {"baseline": 0.6, "other": 0.35}                 # share of training tasks that fail


@dataclass
class Measured:
    episode: dict           # tokens per agent episode, all conditions
    episode_by_cond: dict   # condition name -> tokens per agent episode (prompts with more lessons cost more)
    learn: dict             # mode -> tokens per lesson candidate
    fail: dict              # condition name -> training failure rate
    n_runs: int


def _group(role: str) -> str:
    if role in ("agent:train", "agent:eval"):
        return "main"
    return "val" if role.startswith("agent:") else "learn"


def measure(model: str, roots: list[Path]) -> Measured | None:
    """Average token use over completed runs of `model` found under `roots`."""
    tot = {"main": {"input": 0, "cached": 0, "output": 0}}
    by_cond, eps_cond = {}, {}
    learn_tok, learn_cands, fail, n_eps, n_runs = {}, {}, {}, 0, 0
    seen = set()
    for root in roots:
        for f in Path(root).rglob("summary.json"):
            if f.resolve() in seen or {"invalid", "superseded"} & set(f.parts):
                continue
            seen.add(f.resolve())
            try:
                s = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if s.get("cost", {}).get("model") != model or s.get("status") != "complete":
                continue
            cond = f.parent.parent.name
            mode = CONDITIONS[cond].mode if cond in CONDITIONS else None
            n_runs += 1
            n_eps += s.get("n_episodes", 0)
            eps_cond[cond] = eps_cond.get(cond, 0) + s.get("n_episodes", 0)
            bc = by_cond.setdefault(cond, {"input": 0, "cached": 0, "output": 0})
            fail.setdefault(cond, []).append(s.get("train_failure_rate", 0.0))
            for role, r in s["cost"]["by_role"].items():
                g = _group(role)
                if g == "main":
                    tot["main"]["input"] += r.get("input_tokens", 0)
                    tot["main"]["cached"] += r.get("cache_read_tokens", 0)
                    tot["main"]["output"] += r.get("output_tokens", 0)
                    bc["input"] += r.get("input_tokens", 0)
                    bc["cached"] += r.get("cache_read_tokens", 0)
                    bc["output"] += r.get("output_tokens", 0)
                elif g == "learn" and mode:
                    t = learn_tok.setdefault(mode, {"input": 0, "output": 0})
                    t["input"] += r.get("input_tokens", 0) + r.get("cache_read_tokens", 0)
                    t["output"] += r.get("output_tokens", 0)
            if mode:
                learn_cands[mode] = learn_cands.get(mode, 0) + s.get("learner_counts", {}).get("candidates", 0)
    if not n_runs or not n_eps:
        return None
    episode = {k: v / n_eps for k, v in tot["main"].items()}
    episode_by_cond = {c: {k: v / eps_cond[c] for k, v in t.items()} for c, t in by_cond.items() if eps_cond.get(c)}
    learn = {m: {k: v / learn_cands[m] for k, v in t.items()} for m, t in learn_tok.items() if learn_cands.get(m)}
    return Measured(episode, episode_by_cond, learn, {c: sum(v) / len(v) for c, v in fail.items()}, n_runs)


def _cost(tokens: dict, prices: tuple) -> float:
    pin, pout, pcache = prices
    return (tokens.get("input", 0) * pin + tokens.get("cached", 0) * pcache + tokens.get("output", 0) * pout) / 1e6


def estimate(conditions, seeds, cfg, model: str, prices: tuple | None, roots: list[Path]) -> dict:
    """Print the plan and its cost. Returns the totals (used by tests)."""
    n_checkpoints = 2 + (cfg.n_train - 1) // cfg.eval_every
    eval_eps = n_checkpoints * (5 * cfg.test_per_family + 3 * cfg.regress_per_family)
    trap_tasks = cfg.n_train * (1 - cfg.control_share)
    per_candidate = 2 * cfg.settings.k_validate + (1 if cfg.settings.counterfactual else 0)
    m = measure(model, roots)

    print(f"{'condition':24} {'train':>6} {'eval':>6} {'valid.':>7} {'valid.<=':>9} {'cost':>8} {'cost<=':>8}")
    exp_total = max_total = 0.0
    eps_exp = eps_max = 0
    for c in conditions:
        cond = CONDITIONS[c]
        p_fail = (m.fail.get(c) if m else None)
        if p_fail is None:
            p_fail = DEFAULT_FAIL["baseline" if cond.mode == "none" else "other"]
        learns = cond.mode != "none"                     # the baseline keeps no memory
        cands_exp = cfg.n_train * p_fail if learns else 0
        cands_max = trap_tasks if learns else 0
        validates = cond.mode == "fawcl" and cond.validate
        val_exp = int(round(cands_exp * per_candidate)) if validates else 0
        val_max = int(cands_max * per_candidate) if validates else 0
        n_exp = cfg.n_train + eval_eps + val_exp
        n_max = cfg.n_train + eval_eps + val_max
        eps_exp += n_exp * len(seeds)
        eps_max += n_max * len(seeds)
        cost_exp = cost_max = float("nan")
        if prices:
            ep = (m.episode_by_cond.get(c) or m.episode) if m else DEFAULT_EPISODE
            ln = (m.learn.get(cond.mode) if m else None) or DEFAULT_LEARN.get(cond.mode, DEFAULT_LEARN["fawcl"])
            cost_exp = n_exp * _cost(ep, prices) + cands_exp * _cost(ln, prices)
            cost_max = n_max * _cost(ep, prices) + cands_max * _cost(ln, prices)
            exp_total += cost_exp * len(seeds)
            max_total += cost_max * len(seeds)
        money = (lambda x: f"${x:,.2f}") if prices else (lambda x: "?")
        print(f"{c:24} {cfg.n_train:6} {eval_eps:6} {val_exp:7} {val_max:9} {money(cost_exp):>8} {money(cost_max):>8}")

    print(f"\n{len(seeds)} seed(s): about {eps_exp} agent episodes (at most {eps_max}).")
    if not prices:
        print(f"No price known for {model}; pass --price input,output,cached_input to get a cost.")
        return {"episodes": eps_exp, "episodes_max": eps_max, "cost": None, "cost_max": None}
    print(f"Estimated cost on {model}: about ${exp_total:,.2f}, at most ${max_total:,.2f}.")
    if m:
        print(f"Based on {m.n_runs} earlier completed run(s) of {model}: "
              f"{m.episode['input']:,.0f} input, {m.episode['cached']:,.0f} cached and "
              f"{m.episode['output']:,.0f} output tokens per episode.")
    else:
        print(f"No earlier runs of {model} found, so this uses defaults measured on gpt-4.1 "
              f"({DEFAULT_EPISODE['input']:,} input / {DEFAULT_EPISODE['output']:,} output tokens per episode). "
              "Models that think before answering use far more output tokens: run the smoke preset first, "
              "then estimate again.")
    print("'cost<=' assumes every trap task fails once and is validated; the expected column uses measured "
          "(or default) failure rates.")
    return {"episodes": eps_exp, "episodes_max": eps_max, "cost": exp_total, "cost_max": max_total}
