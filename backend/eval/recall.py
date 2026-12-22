import json
from pathlib import Path

names = ["fixed", "recursive", "recursive_400", "recursive_1200", "section"]
print(f"{'strategy':16s} Hit@5   Hit@10")
for n in names:
    rows = json.loads(Path(f"eval/results/dense_{n}.json").read_text())["per_question"]
    t = len(rows)
    h5 = sum(1 for r in rows if r["rank"] and r["rank"] <= 5) / t
    h10 = sum(1 for r in rows if r["rank"] and r["rank"] <= 10) / t
    print(f"{n:16s} {h5:5.1%}  {h10:5.1%}")