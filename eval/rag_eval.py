"""Retrieval-quality eval harness for the pipeline RAG layer.

Measures hit-rate@k and MRR over a hand-labelled gold set, using ONLY the
retrieval half (`retrieve_context`) — no LLM call, no API key needed. The point
is to make retrieval changes (embedding model, chunking, a re-ranker) *measured*
rather than vibes: run this before and after a change and compare the numbers.

    uv run python eval/rag_eval.py

The gold set is coupled to the reports currently in `data/`. Those files are
gitignored and grow over time, so if the underlying reports change you must
update GOLD to point at the new filenames (or, better, freeze a fixed eval
fixture — see the note at the bottom of this file).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.rag import retrieve_context, SIMILARITY_LOOSE  # noqa: E402

# Files that carry the discriminating findings in the current data set.
INCIDENT_A = "incident_20260624_222630.json"   # city entropy, is_day const, fetch_time, row-count fail
INCIDENT_B = "incident_20260624_225627.json"   # + temperature 450/999 row diagnoses (Madrid/Paris)
OUTLIER_REPORT = "quality_report_20260629_225908.json"  # weathercode outliers

BOTH_INCIDENTS = {INCIDENT_A, INCIDENT_B}

# Each case: a question and the set of report filenames any of which counts as a
# correct retrieval. A question is a "hit@k" if an expected file appears in the
# top-k retrieved chunks.
GOLD = [
    {"q": "What temperature anomalies has the pipeline found?", "expected": {INCIDENT_B}},
    {"q": "Why was a row with a temperature of 450 degrees quarantined?", "expected": {INCIDENT_B}},
    {"q": "Which cities had bad temperature readings?", "expected": {INCIDENT_B}},
    {"q": "Which column had outliers in the weather codes?", "expected": {OUTLIER_REPORT}},
    {"q": "Show me outlier findings from the quality checks.", "expected": {OUTLIER_REPORT}},
    {"q": "Has promotion to gold ever been blocked?", "expected": BOTH_INCIDENTS},
    {"q": "What caused the quality gate to fail?", "expected": BOTH_INCIDENTS},
    {"q": "Was the row count ever too low after quarantine?", "expected": BOTH_INCIDENTS},
    {"q": "Is there a problem with the is_day column?", "expected": BOTH_INCIDENTS},
    {"q": "What did the analysis say about the city column?", "expected": BOTH_INCIDENTS},
    {"q": "Were there issues with the fetch_time column?", "expected": BOTH_INCIDENTS},
    {"q": "How small was the dataset that triggered an incident?", "expected": BOTH_INCIDENTS},
    {"q": "What is the most severe finding in the incident reports?", "expected": BOTH_INCIDENTS},
    {"q": "What corrective actions were recommended about data collection?", "expected": BOTH_INCIDENTS},
    {"q": "What does an incident mean for the pipeline?", "expected": BOTH_INCIDENTS},
]

# Off-topic controls: these should NOT find a strong match. They guard the
# refusal behaviour — top similarity must stay below the "loose" badge cut.
NEGATIVES = [
    "What is the capital of France?",
    "How do I bake sourdough bread?",
]

K_VALUES = [1, 3, 6]
RETRIEVE_N = max(K_VALUES)


def evaluate(gold, retrieve_n=RETRIEVE_N):
    rows = []
    for case in gold:
        r = retrieve_context(case["q"], n_results=retrieve_n)
        files = [s["filename"] for s in r["sources"]]
        expected = case["expected"]
        rank = next((i + 1 for i, f in enumerate(files) if f in expected), None)
        rows.append({
            "q": case["q"],
            "expected": expected,
            "files": files,
            "rank": rank,
            "top_score": r["top_score"],
        })
    return rows


def print_report(rows):
    n = len(rows)
    print("=" * 78)
    print("PER-QUESTION RESULTS")
    print("=" * 78)
    for r in rows:
        ok = r["rank"] is not None and r["rank"] <= max(K_VALUES)
        mark = "PASS" if ok else "FAIL"
        rank_str = f"rank {r['rank']}" if r["rank"] else "MISS"
        print(f"[{mark}] {rank_str:>7} | score {r['top_score']:.2f} | {r['q']}")
        if not ok:
            print(f"         expected one of {sorted(r['expected'])}")
            print(f"         got           {r['files']}")

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    for k in K_VALUES:
        hits = sum(1 for r in rows if r["rank"] is not None and r["rank"] <= k)
        bar = "#" * round(20 * hits / n)
        print(f"hit-rate@{k}: {hits:>2}/{n}  {hits / n:>4.0%}  {bar}")
    mrr = sum((1 / r["rank"]) if r["rank"] else 0 for r in rows) / n
    print(f"MRR        : {mrr:.3f}  (1.0 = correct chunk always ranked first)")


def check_negatives(negatives):
    print()
    print("=" * 78)
    print("OFF-TOPIC CONTROLS  (top score should stay below the 'loose' cut "
          f"of {SIMILARITY_LOOSE})")
    print("=" * 78)
    all_ok = True
    for q in negatives:
        r = retrieve_context(q, n_results=1)
        score = r["top_score"] or 0.0
        ok = score < SIMILARITY_LOOSE
        all_ok = all_ok and ok
        mark = "PASS" if ok else "WARN"
        print(f"[{mark}] score {score:.2f} | {q}")
    return all_ok


if __name__ == "__main__":
    rows = evaluate(GOLD)
    print_report(rows)
    check_negatives(NEGATIVES)
