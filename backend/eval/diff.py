"""Do runs ke beech kin sawaalon ka rank badla.
  python -m eval.diff abl_hybrid_rerank ctx_hybrid_rerank
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
a_label, b_label = sys.argv[1], sys.argv[2]
qpath = sys.argv[3] if len(sys.argv) > 3 else str(HERE / "aiml_eval_questions.jsonl")

texts = {}
for i, line in enumerate((l for l in Path(qpath).read_text(encoding="utf-8").splitlines() if l.strip()), 1):
    texts[f"q{i:02d}"] = json.loads(line)["question"]


def ranks(label):
    rows = json.loads((HERE / "results" / f"{label}.json").read_text())["per_question"]
    return {r["id"]: r["rank"] for r in rows}


ra, rb = ranks(a_label), ranks(b_label)
fmt = lambda r: "-" if r is None else str(r)
big = lambda r: 99 if r is None else r
changed = [(q, ra[q], rb[q]) for q in ra if ra[q] != rb.get(q)]
print(f"{a_label}  ->  {b_label}   ({len(changed)} sawaal badle, rank '-' = top-10 me nahi)\n")
for q, x, y in sorted(changed, key=lambda t: big(t[2]) - big(t[1]), reverse=True):
    tag = "WORSE " if big(y) > big(x) else "better"
    print(f"{tag} {q}: {fmt(x):>2} -> {fmt(y):>2}   {texts.get(q, '')[:75]}")
