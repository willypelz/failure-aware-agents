import os, sys
sys.path.insert(0, os.getcwd())
from pathlib import Path
from fawcl.envfile import load_env
load_env(Path(".env"))
from fawcl.env import make_task, OpsWorld
from fawcl.ledger import Ledger
from fawcl.memory import Lesson
from fawcl.openai_backend import OpenAIBackend

ledger = Ledger("gpt-4.1", 0.15, (2, 8, 0.5))
b = OpenAIBackend(ledger, os.environ["OPENAI_MODEL"])
def run(t, ls):
    w = OpsWorld(t); tr = b.run_episode(t, w, ls, 25, "agent:probe"); return tr, w.evaluate()

for fam in ("deploy",):
    for src in range(700, 703):
        t = make_task(fam, src, f"src-{fam}-{src}")
        tr, o = run(t, [])
        if not o.is_failure:
            print(f"{fam} {src}: agent succeeded unaided, skipped"); continue
        reviewer = o.detail if o.near_miss or fam == "summary" else None
        att = b.attribute(t, tr, o, [], reviewer)
        cand = b.abstract(t, tr, o, att, reviewer)
        les = Lesson("NEW", cand["lesson"], cand["applies_when"], cand["category"], "core", 0.9, {}, "v1", 0, "trace")
        res = [not run(make_task(fam, s, f"chk-{fam}-{s}"), [les])[1].is_failure for s in range(800 + src, 803 + src)]
        print(f"\n{fam} {src}: lesson works on {sum(res)}/3 fresh tasks  [{cand['category']}]")
        print("   ", cand["lesson"]); print("    applies when:", cand["applies_when"])
print(f"\ncost ${ledger.cost():.3f}")
