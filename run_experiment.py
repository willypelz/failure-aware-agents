#!/usr/bin/env python3
"""Run the Failure-Aware Continual Learning experiment.

Examples
  # free, offline plumbing check (numbers mean nothing)
  python run_experiment.py --backend mock --preset pilot

  # see how many episodes a real run makes, and a rough price, without calling the API
  python run_experiment.py --backend claude --preset pilot --estimate

  # real pilot with a spending cap
  python run_experiment.py --backend claude --preset pilot --max-cost 40

  # the same on an OpenAI model (give its id and current prices per million tokens)
  python run_experiment.py --backend openai --model <model-id> --price 1.25,10,0.125 --preset smoke --max-cost 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from fawcl.envfile import load_env
from fawcl.estimate import estimate
from fawcl.ledger import PRICES, Ledger
from fawcl.loop import CONDITIONS, LoopSettings
from fawcl.runner import RunConfig, finished_run, run_config, run_one

PRESETS = {
    "smoke": dict(conditions=["baseline", "fawcl"], seeds=[0],
                  cfg=RunConfig(n_train=15, eval_every=15, test_per_family=1, regress_per_family=1,
                                val_per_family=3, audit_every=5)),
    "pilot": dict(conditions=["baseline", "reflexion", "expel", "reflexion-review", "expel-review", "fawcl",
                              "fawcl-no-validate"], seeds=[0, 1],
                  cfg=RunConfig(n_train=40, eval_every=20, test_per_family=2, regress_per_family=2,
                                val_per_family=4, audit_every=10)),
    "full": dict(conditions=list(CONDITIONS), seeds=[0, 1, 2, 3, 4],
                 cfg=RunConfig(n_train=100, eval_every=25, test_per_family=4, regress_per_family=3,
                               val_per_family=8, audit_every=10, drift_at=0.6)),
}


def main() -> int:
    loaded = load_env(Path(__file__).resolve().parent / ".env")
    env = os.environ.get
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mock", "claude", "openai"], default="mock")
    ap.add_argument("--preset", choices=list(PRESETS), default="smoke")
    ap.add_argument("--conditions", help="comma list; overrides the preset. Options: " + ", ".join(CONDITIONS))
    ap.add_argument("--seeds", help="comma list of ints; overrides the preset")
    ap.add_argument("--n-train", type=int)
    ap.add_argument("--drift-at", type=float, help="fraction of the stream at which drift (v2) starts, e.g. 0.6")
    ap.add_argument("--k-validate", type=int)
    ap.add_argument("--model", help="model id for the agent and the learner "
                    "(default claude-opus-5-5 for --backend claude; required for --backend openai)")
    ap.add_argument("--effort", default=env("CLAUDE_EFFORT", "medium"), choices=["low", "medium", "high", "xhigh", "max"],
                    help="Claude only: output_config.effort")
    ap.add_argument("--reasoning-effort", default=env("OPENAI_REASONING_EFFORT"), help="OpenAI only: reasoning_effort, sent only when given "
                    "(e.g. low, medium, high; models without reasoning reject it)")
    ap.add_argument("--price", help="USD per million tokens as input,output,cached_input "
                    "(e.g. 1.25,10,0.125); needed for cost tracking and --max-cost on models not in fawcl/ledger.py")
    ap.add_argument("--max-cost", type=float, default=float(env("MAX_COST")) if env("MAX_COST") else None, help="stop each run when its estimated spend passes this many USD")
    ap.add_argument("--total-budget", type=float, default=float(env("TOTAL_BUDGET")) if env("TOTAL_BUDGET") else None,
                    help="USD cap for this whole command, shared across every condition and seed")
    ap.add_argument("--rerun", action="store_true",
                    help="run again even if a complete run with the same settings and code already exists")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--estimate", action="store_true", help="print planned episode counts and a rough cost; no API calls")
    a = ap.parse_args()
    if loaded:
        print(f"Loaded from .env: {', '.join(sorted(loaded))}")
    if a.backend == "claude":
        a.model = a.model or env("CLAUDE_MODEL")
    elif a.backend == "openai":
        a.model = a.model or env("OPENAI_MODEL")
        a.price = a.price or env("OPENAI_PRICE")

    p = PRESETS[a.preset]
    conditions = a.conditions.split(",") if a.conditions else p["conditions"]
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else p["seeds"]
    cfg: RunConfig = replace(p["cfg"], settings=LoopSettings())
    if a.n_train:
        cfg = replace(cfg, n_train=a.n_train)
    if a.drift_at is not None:
        if not 0 < a.drift_at < 1:
            ap.error(f"--drift-at is a fraction of the training stream between 0 and 1 (e.g. 0.6), not {a.drift_at}")
        cfg = replace(cfg, drift_at=a.drift_at)
    if a.k_validate is not None:
        cfg.settings.k_validate = a.k_validate
    bad = [c for c in conditions if c not in CONDITIONS]
    if bad:
        ap.error(f"unknown condition(s): {bad}")
    if a.backend == "openai" and not a.model:
        ap.error("--backend openai needs a model: set OPENAI_MODEL in .env or pass --model")
    model = {"mock": "mock", "claude": a.model or "claude-opus-5-5"}.get(a.backend, a.model)
    prices = None
    if a.price:
        try:
            prices = tuple(float(x) for x in a.price.split(","))
            assert len(prices) == 3
        except (ValueError, AssertionError):
            ap.error("--price must be three numbers: input,output,cached_input")
    prices = prices or PRICES.get(model)
    if prices is None and (a.max_cost is not None or a.total_budget is not None):
        ap.error(f"--max-cost needs a price for {model}: set OPENAI_PRICE in .env or pass --price input,output,cached_input")
    if prices is None and not a.estimate:
        print(f"WARNING: no price for {model}; token counts are logged but cost is unknown and nothing caps spend.\n")

    if a.estimate:
        est_model = model if model != "mock" else "claude-opus-5-5"
        estimate(conditions, seeds, cfg, est_model, prices if model != "mock" else PRICES[est_model],
                 roots=[Path(a.out), Path(__file__).resolve().parent / "runs"])
        return 0

    out = Path(a.out) / (a.backend if a.backend == "mock" else model.replace("/", "_"))
    def make_backend(ledger, seed):
        if a.backend == "mock":
            from fawcl.backends import MockBackend
            return MockBackend(ledger, seed=seed)
        if a.backend == "openai":
            from fawcl.openai_backend import OpenAIBackend
            return OpenAIBackend(ledger, model=model, reasoning_effort=a.reasoning_effort)
        from fawcl.backends import ClaudeBackend
        return ClaudeBackend(ledger, model=model, effort=a.effort, learner_effort=a.effort)

    if a.backend == "mock":
        print("MOCK BACKEND: tests the pipeline only. Results are not evidence for any claim.\n")
    else:
        try:                                   # fail before creating any run folder
            make_backend(Ledger(model, None, prices), 0).preflight()
        except Exception as e:                 # noqa: BLE001 - report any API or credential problem plainly
            print(f"Pre-flight call to {model} failed, so nothing was run:\n  {type(e).__name__}: {e}")
            return 2
    rows, spent = [], 0.0
    for seed in seeds:
        for c in conditions:
            cap = a.max_cost
            if a.total_budget is not None:
                remaining = a.total_budget - spent
                if remaining <= 0:
                    print(f"{c:22} seed={seed}  skipped: total budget ${a.total_budget:.2f} used up")
                    continue
                cap = remaining if cap is None else min(cap, remaining)
            ledger = Ledger(model, cap, prices)
            backend = make_backend(ledger, seed)
            run_dir = out / c / f"seed{seed}"
            reused = None if a.rerun else finished_run(run_dir, run_config(c, seed, backend, ledger, cfg))
            if reused:
                rows.append(reused)
                print(f"{c:22} seed={seed}  already complete with these settings and code: reused, $0")
                continue
            if run_dir.exists() and any(run_dir.iterdir()):
                # unfinished, or made with other settings or code: keep it, but out of the results
                import time as _t
                base = out / "superseded" / f"{c}-seed{seed}-{_t.strftime('%Y%m%d-%H%M%S')}"
                dest, k = base, 1
                while dest.exists():                     # two moves in the same second
                    k += 1
                    dest = base.with_name(f"{base.name}-{k}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                run_dir.rename(dest)
                print(f"{c:22} seed={seed}  earlier run moved to {dest}")
            s = run_one(c, seed, backend, ledger, cfg, run_dir)
            rows.append(s)
            spent += s["cost"]["estimated_cost_usd"] if s["cost"]["estimated_cost_usd"] == s["cost"]["estimated_cost_usd"] else 0
            print(f"{c:22} seed={seed}  test {s['checkpoints'][0]['test_success']}->{s['final_test_success']}  "
                  f"regress {s['checkpoints'][0]['regression_success']}->{s['final_regression_success']}  "
                  f"train fail {s['train_failure_rate']}  lessons {s['memory']['active_final']}  "
                  f"${s['cost']['estimated_cost_usd']:.2f}  [{s['status']}]".replace("$nan", "cost unknown"))
    if a.total_budget is not None:
        print(f"\nEstimated total spend: ${spent:.2f} of ${a.total_budget:.2f}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.json").write_text(json.dumps([{"condition": r["condition"], "seed": r["seed"]} for r in rows]))
    print(f"\nWrote {out}/. Aggregate with: python analyze.py {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
