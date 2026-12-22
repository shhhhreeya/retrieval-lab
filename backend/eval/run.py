"""Retrieval evaluation (LLM ke bina => free + fast).

  python -m eval.run --project aiml --label dense_recursive
  python -m eval.run --project aiml --label dense_recursive --with-llm   # refusal check (API calls)
  python -m eval.run --compare                                           # saved runs ka table

Question fields:
  type           : text | table | formula | unanswerable
  expected_pages : PDF page numbers jahan answer hai (unanswerable ke liye [])
  must_contain   : (optional) retrieved chunk me ye substring hona chahiye -> stricter hit
  source         : (optional) filename, agar project me kai PDFs hain
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).parent
KS = (1, 3, 5, 10)
MAX_K = 10


from app.retrieval import RETRIEVERS  # dense | bm25 | hybrid | dense_rerank | hybrid_rerank


def is_relevant(hit: dict, q: dict) -> bool:
    m = hit["meta"]
    if m["page_number"] not in q["expected_pages"]:
        return False
    if q.get("source") and m["filename"] != q["source"]:
        return False
    terms = q.get("must_contain") or []
    text = hit["text"].lower()
    return all(t.lower() in text for t in terms)


def first_relevant_rank(hits: list[dict], q: dict) -> int | None:
    for i, h in enumerate(hits, 1):
        if is_relevant(h, q):
            return i
    return None


def score(questions: list[dict], retrieve) -> dict:
    per_q, by_type = [], defaultdict(list)
    unanswerable = []
    for q in questions:
        hits = retrieve(q["question"], MAX_K)
        if q["type"] == "unanswerable":
            unanswerable.append({"id": q["id"], "top1_score": hits[0]["score"] if hits else 0.0})
            continue
        rank = first_relevant_rank(hits, q)
        row = {"id": q["id"], "type": q["type"], "rank": rank}
        per_q.append(row)
        by_type[q["type"]].append(row)

    def agg(rows):
        n = len(rows)
        out = {"n": n}
        for k in KS:
            out[f"hit@{k}"] = round(sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n, 3) if n else 0
        out["mrr"] = round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 3) if n else 0
        return out

    return {
        "overall": agg(per_q),
        "by_type": {t: agg(rows) for t, rows in by_type.items()},
        "misses": [r["id"] for r in per_q if r["rank"] is None or r["rank"] > 5],
        "unanswerable_top1": unanswerable,
        "per_question": per_q,
    }


def refusal_check(questions, retrieve, sleep_s=4.0, retries=3) -> dict:
    """Unanswerable sawaalon pe LLM 'nahi mila' bolta hai ya nahi. Free-tier rate limit ke liye sleep+retry."""
    from app.llm import answer
    results = []
    for q in (x for x in questions if x["type"] == "unanswerable"):
        hits = retrieve(q["question"], 5)
        text = None
        for attempt in range(retries):
            try:
                text = answer(q["question"], hits)
                break
            except Exception as e:  # 429 etc.
                print(f"  {q['id']}: retry {attempt + 1} ({type(e).__name__})")
                time.sleep(sleep_s * (attempt + 2))
        refused = text is not None and "nahi mila" in text.lower()
        results.append({"id": q["id"], "refused": refused, "answer": (text or "")[:200]})
        time.sleep(sleep_s)
    n = len(results)
    return {"n": n, "refusal_rate": round(sum(r["refused"] for r in results) / n, 3) if n else None, "items": results}


def load_questions(path: str) -> list[dict]:
    """questions.json (list) ya .jsonl (ek line = ek sawaal) dono chalte hain.
    jsonl me 'category' -> 'type', id auto (q01...), 'expected_answer' optional."""
    raw = Path(path).read_text(encoding="utf-8")
    if path.endswith(".jsonl"):
        rows = [json.loads(l) for l in raw.splitlines() if l.strip()]
    else:
        rows = json.loads(raw)
    out = []
    for i, r in enumerate(rows, 1):
        q = dict(r)
        q.setdefault("id", f"q{i:02d}")
        if "type" not in q:
            q["type"] = q.pop("category")
        if q.get("answerable") is False:
            q["type"] = "unanswerable"
        q.setdefault("expected_pages", [])
        out.append(q)
    return out


def validate(questions: list[dict]) -> None:
    ids = set()
    for q in questions:
        assert q["id"] not in ids, f"duplicate id {q['id']}"
        ids.add(q["id"])
        assert q["type"] in {"text", "table", "formula", "unanswerable"}, f"{q['id']}: bad type"
        if q["type"] == "unanswerable":
            assert not q["expected_pages"], f"{q['id']}: unanswerable ke expected_pages khali hone chahiye"
        else:
            assert q["expected_pages"], f"{q['id']}: expected_pages bharo"


def print_report(label: str, res: dict) -> None:
    o = res["overall"]
    print(f"\n=== {label} ===")
    print(f"answerable questions: {o['n']}")
    print("Hit@1 {hit@1:.1%} | Hit@3 {hit@3:.1%} | Hit@5 {hit@5:.1%} | Hit@10 {hit@10:.1%} | MRR {mrr:.3f}".format(**o))
    for t, a in res["by_type"].items():
        print(f"  {t:8s} n={a['n']:<3d} Hit@5 {a['hit@5']:.1%}  MRR {a['mrr']:.3f}")
    if res["misses"]:
        print("Hit@5 miss:", ", ".join(res["misses"]))
    if res["unanswerable_top1"]:
        s = [u["top1_score"] for u in res["unanswerable_top1"]]
        print(f"unanswerable top-1 score: min {min(s):.3f}, max {max(s):.3f}")
    if "refusal" in res:
        print(f"refusal rate: {res['refusal']['refusal_rate']:.1%} ({res['refusal']['n']} q)")


def compare(prefix: str = "") -> None:
    runs = sorted(p for p in (EVAL_DIR / "results").glob("*.json") if p.stem.startswith(prefix))
    if not runs:
        print("Koi saved run nahi mila.")
        return
    print(f"| {'Setup':26s} | Hit@1 | Hit@3 | Hit@5 | Hit@10 |  MRR  |")
    print("|" + "-" * 28 + "|-------|-------|-------|--------|-------|")
    for p in runs:
        d = json.loads(p.read_text())
        rows = d["per_question"]
        n = len(rows)
        h = {k: sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n for k in (1, 3, 5, 10)}
        print(f"| {p.stem:26s} | {h[1]:5.1%} | {h[3]:5.1%} | {h[5]:5.1%} | {h[10]:5.1%}  | {d['overall']['mrr']:.3f} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="default")
    ap.add_argument("--retriever", default="dense", choices=list(RETRIEVERS))
    ap.add_argument("--label", default=None, help="results file ka naam, e.g. dense_recursive")
    ap.add_argument("--questions", default=str(EVAL_DIR / "questions.json"))
    ap.add_argument("--source", default=None, help="answerable sawaalon ka PDF filename, e.g. attention_is_all_you_need.pdf")
    ap.add_argument("--with-llm", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--filter", default="", help="--compare me sirf is prefix wale runs")
    a = ap.parse_args()

    if a.compare:
        return compare(a.filter)

    questions = load_questions(a.questions)
    if a.source:
        for q in questions:
            if q["type"] != "unanswerable" and not q.get("source"):
                q["source"] = a.source
    validate(questions)
    fn = RETRIEVERS[a.retriever]
    retrieve = lambda query, k: fn(a.project, query, k)

    res = score(questions, retrieve)
    if a.with_llm:
        res["refusal"] = refusal_check(questions, retrieve)
    label = a.label or a.retriever
    print_report(label, res)
    (EVAL_DIR / "results" / f"{label}.json").write_text(json.dumps(res, indent=2))
    print(f"\nsaved -> eval/results/{label}.json")


if __name__ == "__main__":
    main()
