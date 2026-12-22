"""Answer-level eval (retrieval + LLM): kya final answer me sahi values aayi?

  python -m eval.answers --project aiml_ctx_vision --label ans_vision --questions eval/aiml_answer_questions.jsonl
Har line: {"question": "...", "type": "table|figure|formula|text", "answer_contains": ["28.45", "17.82"]}
answer_contains me sab strings answer me honi chahiye (case aur spaces ignore). Numbers table/page image se khud verify karo.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from app.retrieval import RETRIEVERS

EVAL_DIR = Path(__file__).parent


def norm(s: str) -> str:
    return re.sub(r"[\s$\\{}]+", "", s.lower().replace("\u2212", "-"))


def main() -> None:
    from app.llm import answer

    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--retriever", default="hybrid", choices=list(RETRIEVERS))
    ap.add_argument("--sleep", type=float, default=4.0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in Path(a.questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    results, by_type = [], defaultdict(list)
    for i, q in enumerate(rows, 1):
        hits = RETRIEVERS[a.retriever](a.project, q["question"], 5)
        text = None
        for attempt in range(4):
            try:
                text = answer(q["question"], hits)
                break
            except Exception as e:
                print(f"  q{i:02d}: retry {attempt + 1} ({type(e).__name__})")
                time.sleep(a.sleep * (attempt + 2))
        ok = text is not None and all(norm(x) in norm(text) for x in q["answer_contains"])
        missing = [x for x in q["answer_contains"] if text is None or norm(x) not in norm(text)]
        kinds = sorted({h["meta"].get("kind", "text") for h in hits})
        print(f"q{i:02d} [{q.get('type', '?'):7s}] {'PASS' if ok else 'FAIL'}  sources={kinds}  missing={missing}")
        results.append({"id": f"q{i:02d}", "type": q.get("type", "?"), "pass": ok, "missing": missing, "answer": text})
        by_type[q.get("type", "?")].append(ok)
        time.sleep(a.sleep)

    n = len(results)
    print(f"\n=== {a.label}: {sum(r['pass'] for r in results)}/{n} passed ({sum(r['pass'] for r in results) / max(n, 1):.1%})")
    for t, v in by_type.items():
        print(f"  {t:7s} {sum(v)}/{len(v)}")
    out = EVAL_DIR / "results_answers"
    out.mkdir(exist_ok=True)
    (out / f"{a.label}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
