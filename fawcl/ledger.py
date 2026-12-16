"""Token and cost accounting by role, so conditions can be compared at matched
compute (the full loop makes many more model calls than a baseline)."""
from __future__ import annotations

from collections import defaultdict

# USD per million tokens: (input, output, cache read). Estimates only - check
# current pricing before budgeting a real run. Cache writes are billed at 1.25x input.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-fable-5-2": (8.00, 40.00, 0.20),
    "mock": (0.0, 0.0, 0.0),
}


class BudgetExceeded(Exception):
    pass


class Ledger:
    def __init__(self, model: str, max_cost: float | None = None, prices: tuple | None = None):
        """prices: (input, output, cache read) USD per million tokens; overrides the PRICES table."""
        self.model = model
        self.max_cost = max_cost
        self.prices = prices or PRICES.get(model)
        self.by_role: dict[str, dict] = defaultdict(lambda: defaultdict(int))

    def add(self, role: str, input_tokens: int = 0, output_tokens: int = 0,
            cache_read: int = 0, cache_write: int = 0, calls: int = 1):
        r = self.by_role[role]
        r["calls"] += calls
        r["input_tokens"] += input_tokens or 0
        r["output_tokens"] += output_tokens or 0
        r["cache_read_tokens"] += cache_read or 0
        r["cache_write_tokens"] += cache_write or 0

    def add_usage(self, role: str, usage) -> None:
        """Record an SDK `Usage` object (fields may be None)."""
        self.add(role, getattr(usage, "input_tokens", 0) or 0, getattr(usage, "output_tokens", 0) or 0,
                 getattr(usage, "cache_read_input_tokens", 0) or 0,
                 getattr(usage, "cache_creation_input_tokens", 0) or 0)

    def cost(self, roles=None) -> float:
        if self.prices is None:
            return float("nan")
        pin, pout, pcache = self.prices
        total = 0.0
        for role, r in self.by_role.items():
            if roles and not any(role.startswith(x) for x in roles):
                continue
            total += (r["input_tokens"] * pin + r["output_tokens"] * pout + r["cache_read_tokens"] * pcache
                      + r["cache_write_tokens"] * pin * 1.25) / 1e6
        return total

    def check_budget(self):
        if self.max_cost is not None and self.prices is not None and self.cost() > self.max_cost:
            raise BudgetExceeded(f"estimated spend ${self.cost():.2f} passed the --max-cost ${self.max_cost:.2f}")

    def to_dict(self) -> dict:
        return {"model": self.model, "prices_per_mtok": self.prices, "estimated_cost_usd": round(self.cost(), 4),
                "by_role": {k: dict(v) for k, v in self.by_role.items()}}
