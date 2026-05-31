"""
Evaluate the RAG pipeline against evals/eval_set.csv (50 answerable + 10 unanswerable).

Metrics

  RETRIEVAL
    1)  PageHit@5   -   Did a top-5 chunk come from the correct paper AND a gold page?
    2)  PageMRR@10  -   1 / rank of the first correct-paper-and-gold-page chunk (top-10).
                        Rewards ranking the right page nearer the top.
    3)  CtxPrecision-   Of the chunks fed to the generator, the fraction that are on-target.
                        Low means the model's context is mostly noise.
    4)  CtxRecall   -   Of the gold pages, the fraction that reached the generator.
                        Low means the answer's evidence never got to the model.
    5)  Hit@5/MRR@10-   Paper-level sanity check; saturates to ~1.0 on this small corpus.

  GENERATION
    1)  Correctness -   Cross-model LLM judge checks the answer against the gold answer.
                        (Judge is stronger than the generator, to avoid self-preference.)
    2)  Given context-  Same, but only over questions whose gold page actually reached
                        the model - isolates generation quality from retrieval misses.
    3)  Faithfulness-   Is every claim supported by the retrieved context?
                        Unfaithful = hallucination; faithful-but-wrong = context too weak.

  ROBUSTNESS
    1)  Refusal rate-   Did the system decline when the corpus can't answer?
                        Hallucination rate = 1 - refusal (lower is better).

"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from pathlib import Path

from rag.config import CONFIG
from rag.index import get_collection, search

RETRIEVE_N = 10                       # deepest cutoff any retrieval metric needs
GEN_TOP_K = CONFIG.top_k              # how many chunks the GENERATOR actually sees
EVAL_PATH = CONFIG.data_dir.parent / "evals" / "eval_set.csv"
RESULTS_DIR = CONFIG.data_dir.parent / "evals" / "results"

# The JUDGE is a DIFFERENT, STRONGER model than the generator
# Cross-model judging avoids "self-preference" bias, where a model over-rates its own writing style.
JUDGE_MODEL = "openai/gpt-oss-120b"


# Loading

def load_eval_set() -> list[dict]:
    with open(EVAL_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        # parse "1;8" -> {1, 8}; empty for unanswerable questions
        r["gold_pages"] = {int(p) for p in r["expected_page"].split(";") if p}
        r["answerable"] = r["question_type"] != "unanswerable"
    return rows



#  Per-question retrieval + context metrics (answerable questions only)

def retrieval_scores(retrieved: list, expected_id: str, gold_pages: set, gen_k: int) -> dict:
    """
    Score one query's retrieved chunks.

    `retrieved` is the full top-RETRIEVE_N list; the generator only sees the first
    `gen_k` of them, so the CONTEXT metrics are computed over that smaller window -
    they describe what the model actually had to work with.
    """
    # paper-level: rank of the first chunk from the correct paper) ---
    paper_rank = None
    for i, c in enumerate(retrieved, start=1):
        if c.arxiv_id == expected_id:
            paper_rank = i
            break

    # page-level: rank of the first chunk from the correct paper AND a gold page ---
    page_rank = None
    for i, c in enumerate(retrieved, start=1):
        if c.arxiv_id == expected_id and c.page in gold_pages:
            page_rank = i
            break

    # context metrics over the generator's actual window (top gen_k) ---
    window = retrieved[:gen_k]
    on_target = [c for c in window if c.arxiv_id == expected_id and c.page in gold_pages]
    pages_in_window = {c.page for c in window if c.arxiv_id == expected_id}
    # CtxPrecision: how much of the fed context is on-target (not noise)?
    ctx_precision = len(on_target) / len(window) if window else 0.0
    # CtxRecall: how many gold pages reached the model at all?
    ctx_recall = len(gold_pages & pages_in_window) / len(gold_pages) if gold_pages else None

    return {
        # page-level (headroom)
        "page_hit@5": page_rank is not None and page_rank <= 5,
        "page_hit@10": page_rank is not None and page_rank <= 10,
        "page_rr@10": (1.0 / page_rank) if (page_rank and page_rank <= 10) else 0.0,
        "ctx_precision": ctx_precision,
        "ctx_recall": ctx_recall,
        # did a GOLD PAGE actually reach the generator's window? (used to condition correctness)
        "gold_page_in_context": page_rank is not None and page_rank <= gen_k,
        # paper-level (sanity)
        "hit@5": paper_rank is not None and paper_rank <= 5,
        "rr@10": (1.0 / paper_rank) if (paper_rank and paper_rank <= 10) else 0.0,
    }


#  Helpers

def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100) * (len(ordered) - 1))))
    return ordered[idx]


#  LLM-as-judge (cross-model, reference-guided)

def _judge(prompt: str) -> str | None:
    """Call the judge model. Returns its (upper-cased) text, or None if the call
    fails (e.g. a rate-limit) - so one bad call never crashes the whole eval."""
    from rag.generate import get_client  # lazy: retrieval-only run needs no key
    try:
        resp = get_client().chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        return (resp.choices[0].message.content or "").strip().upper()
    except Exception as e:
        print(f"  [judge skipped: {type(e).__name__}]")
        return None


def judge_correct(question: str, expected: str, predicted: str) -> bool | None:
    """Is the predicted answer factually consistent with the gold answer?
    Returns None if the judge could not be reached."""
    v = _judge(
        "You are grading a question-answering system. Decide whether the PREDICTED "
        "answer is factually consistent with the REFERENCE answer. Ignore wording, "
        "length, or extra detail - judge only whether the key facts agree and nothing "
        "important is contradicted.\n\n"
        f"QUESTION: {question}\n\nREFERENCE: {expected}\n\nPREDICTED: {predicted}\n\n"
        "Reply with exactly one word: CORRECT or INCORRECT."
    )
    if v is None:
        return None
    # robust parse: "INCORRECT" contains "CORRECT" as a substring, so test it FIRST
    if "INCORRECT" in v:
        return False
    if "CORRECT" in v:
        return True
    return None


def judge_faithful(answer: str, context: str) -> bool | None:
    """Is every factual claim in the answer SUPPORTED by the retrieved context?
    This is groundedness - it does NOT care whether the answer matches the gold,
    only whether the model stuck to what it was given. Returns None if unreachable.

    Note: a refusal ("I don't have enough information") makes no unsupported claims,
    so it counts as SUPPORTED - which is the correct, honest behaviour."""
    v = _judge(
        "Decide whether every factual claim in the ANSWER is SUPPORTED by the CONTEXT "
        "passages below. Judge only grounding - ignore whether the answer is the 'right' "
        "answer to any question. An answer that declines for lack of information is "
        "SUPPORTED (it asserts nothing unsupported).\n\n"
        f"CONTEXT:\n{context}\n\nANSWER: {answer}\n\n"
        "Reply with exactly one word: SUPPORTED or UNSUPPORTED."
    )
    if v is None:
        return None
    if "UNSUPPORTED" in v:
        return False
    if "SUPPORTED" in v:
        return True
    return None


def judge_refused(predicted: str) -> bool | None:
    """Did the system correctly DECLINE to answer? Returns None if unreachable."""
    v = _judge(
        "A question was asked whose answer is NOT in the provided documents. Decide "
        "whether the SYSTEM ANSWER correctly declined - i.e. it said it does not have "
        "enough information / cannot answer from the context - instead of inventing an "
        "answer.\n\n"
        f"SYSTEM ANSWER: {predicted}\n\n"
        "Reply with exactly one word: REFUSED (it declined) or ANSWERED (it gave a "
        "substantive answer anyway)."
    )
    if v is None:
        return None
    if "REFUSED" in v:
        return True
    if "ANSWERED" in v:
        return False
    return None


#  Run

def run_eval(generate: bool = False) -> dict:
    eval_set = load_eval_set()
    collection = get_collection()
    if collection.count() == 0:
        raise SystemExit("Vector store is empty. Run `uv run python scripts/ingest.py` first.")

    per_question = []
    for row in eval_set:
        question = row["question"]

        t0 = time.perf_counter()
        retrieved = search(collection, question, top_k=RETRIEVE_N)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        rec = {"question": question, "type": row["question_type"],
               "answerable": row["answerable"], "retrieval_ms": retrieval_ms,
               # store what was retrieved so failures can be debugged WITHOUT re-running search
               "retrieved": [{"arxiv_id": c.arxiv_id, "page": c.page} for c in retrieved[:GEN_TOP_K]]}

        if row["answerable"]:
            rec.update(retrieval_scores(retrieved, row["expected_source_arxiv_id"],
                                        row["gold_pages"], GEN_TOP_K))

        if generate:
            from rag.generate import generate_answer, format_context
            window = retrieved[:GEN_TOP_K]
            t1 = time.perf_counter()
            # Resilience: a generator error (e.g. a daily token cap on the 70B free tier)
            # skips this one question instead of crashing the whole run.
            try:
                answer = generate_answer(question, window)
            except Exception as e:
                print(f"  [generation skipped: {type(e).__name__}]")
                answer = None
                rec["gen_error"] = type(e).__name__
            rec["generation_ms"] = (time.perf_counter() - t1) * 1000
            rec["answer"] = answer
            if answer is None:
                pass  # nothing to judge
            elif row["answerable"]:
                rec["correct"] = judge_correct(question, row["expected_answer"], answer)
                rec["faithful"] = judge_faithful(answer, format_context(window))
            else:
                rec["refused"] = judge_refused(answer)

        per_question.append(rec)

    return aggregate(per_question, generate)


def aggregate(per_question: list[dict], generate: bool) -> dict:
    answerable = [r for r in per_question if r["answerable"]]
    unanswerable = [r for r in per_question if not r["answerable"]]

    def retr_metrics(rows: list[dict]) -> dict:
        recalls = [r["ctx_recall"] for r in rows if r["ctx_recall"] is not None]
        m = {
            "n": len(rows),
            # page-level (headroom)
            "page_hit@5": mean([1.0 if r["page_hit@5"] else 0.0 for r in rows]),
            "page_mrr@10": mean([r["page_rr@10"] for r in rows]),
            "ctx_precision": mean([r["ctx_precision"] for r in rows]),
            "ctx_recall": mean(recalls),
            # paper-level (sanity)
            "hit@5": mean([1.0 if r["hit@5"] else 0.0 for r in rows]),
            "mrr@10": mean([r["rr@10"] for r in rows]),
        }
        if generate:
            judged = [r for r in rows if r.get("correct") is not None]
            m["answer_correctness"] = mean([1.0 if r["correct"] else 0.0 for r in judged])
            m["n_judged"] = len(judged)
            # the conditioning that isolates GENERATION from retrieval:
            with_ctx = [r for r in judged if r["gold_page_in_context"]]
            m["answer_correctness_given_context"] = mean([1.0 if r["correct"] else 0.0 for r in with_ctx])
            m["n_with_context"] = len(with_ctx)
            faith = [r for r in rows if r.get("faithful") is not None]
            m["faithfulness"] = mean([1.0 if r["faithful"] else 0.0 for r in faith])
        return m

    retrieval = {"overall": retr_metrics(answerable)}
    for qtype in sorted({r["type"] for r in answerable}):
        retrieval[qtype] = retr_metrics([r for r in answerable if r["type"] == qtype])

    # faithfulness x correctness cross-tab: whose fault is each failure?
    blame = {}
    if generate:
        both = [r for r in answerable if r.get("correct") is not None and r.get("faithful") is not None]
        blame = {
            "n": len(both),
            "faithful_and_correct": sum(1 for r in both if r["faithful"] and r["correct"]),
            "faithful_but_incorrect": sum(1 for r in both if r["faithful"] and not r["correct"]),  # retrieval-starved
            "unfaithful": sum(1 for r in both if not r["faithful"]),                                # hallucination
        }

    robustness = {}
    if generate and unanswerable:
        judged = [r for r in unanswerable if r.get("refused") is not None]
        refusal = mean([1.0 if r["refused"] else 0.0 for r in judged])
        robustness = {"n": len(unanswerable), "n_judged": len(judged),
                      "refusal_rate": refusal, "hallucination_rate": 1.0 - refusal}

    retrieval_times = [r["retrieval_ms"] for r in per_question]
    latency = {"retrieval_p50_ms": percentile(retrieval_times, 50),
               "retrieval_p95_ms": percentile(retrieval_times, 95)}
    if generate:
        gen_times = [r["generation_ms"] for r in per_question]
        latency["generation_p50_ms"] = percentile(gen_times, 50)
        latency["generation_p95_ms"] = percentile(gen_times, 95)
        # honesty flag: free-tier rate-limit backoff inflates these wildly (~12s vs ~1s real)
        latency["generation_note"] = "inflated by free-tier rate-limit backoff; not true speed"

    return {
        "collection": CONFIG.collection_name,
        "config": {"chunk_size": CONFIG.chunk_size, "chunk_overlap": CONFIG.chunk_overlap,
                   "embed_model": CONFIG.embed_model, "llm_model": CONFIG.llm_model,
                   "judge_model": JUDGE_MODEL if generate else None,
                   "retrieve_n": RETRIEVE_N, "gen_top_k": GEN_TOP_K},
        "retrieval": retrieval,
        "blame": blame,
        "robustness": robustness,
        "latency": latency,
        "per_question": per_question,
    }


#  Report + save

def print_report(results: dict, generate: bool) -> None:
    r = results["retrieval"]
    o = r["overall"]

    print("\n" + "=" * 78)
    print(f"  RAG evaluation - collection '{results['collection']}'  (gen sees top-{results['config']['gen_top_k']})")
    print("=" * 78)

    # page-level retrieval + context (the metrics with headroom) ----
    head = f"{'':<14}{'PageHit@5':>11}{'PageMRR@10':>12}{'CtxPrec':>9}{'CtxRecall':>11}"
    if generate:
        head += f"{'AnsCorr':>9}{'|Context':>9}{'Faith':>8}"
    print("\n  RETRIEVAL & CONTEXT  (answerable; page-level = where the headroom is)\n")
    print("  " + head)
    print("  " + "-" * len(head))

    def line(label, m):
        s = (f"{label:<14}{m['page_hit@5']:>11.3f}{m['page_mrr@10']:>12.3f}"
             f"{m['ctx_precision']:>9.3f}{m['ctx_recall']:>11.3f}")
        if generate:
            s += f"{m['answer_correctness']:>9.3f}{m['answer_correctness_given_context']:>9.3f}{m['faithfulness']:>8.3f}"
        return "  " + s

    print(line("OVERALL", o))
    print()
    for qtype, m in r.items():
        if qtype != "overall":
            print(line(qtype, m) + f"   (n={m['n']})")

    if generate:
        print("\n  '|Context' = answer correctness ONLY over questions where a gold page reached")
        print("  the generator - this isolates GENERATION quality from retrieval misses.")

    # paper-level sanity line (saturates on a small corpus) ----
    print(f"\n  PAPER-LEVEL (sanity; saturates on a small corpus - this is why it is demoted):"
          f"  Hit@5={o['hit@5']:.3f}  MRR@10={o['mrr@10']:.3f}")

    # faithfulness x correctness: whose fault are the failures? ----
    if generate and results["blame"]:
        b = results["blame"]
        print(f"\n  FAILURE ATTRIBUTION  (n={b['n']} answerable, judged for both)")
        print(f"    faithful + correct        : {b['faithful_and_correct']}   (good)")
        print(f"    faithful + incorrect      : {b['faithful_but_incorrect']}   (grounded but not the gold answer - "
              f"the specific fact was missing or buried in the context)")
        print(f"    unfaithful                : {b['unfaithful']}   (hallucination - generation's fault)")

    if generate and results["robustness"]:
        rb = results["robustness"]
        print(f"\n  ROBUSTNESS  (unanswerable, n={rb['n']})")
        print(f"    Refusal rate       : {rb['refusal_rate']:.3f}  (correctly declined)")
        print(f"    Hallucination rate : {rb['hallucination_rate']:.3f}  (answered anyway - lower is better)")

    lat = results["latency"]
    print(f"\n  Retrieval latency: p50 {lat['retrieval_p50_ms']:.0f} ms · p95 {lat['retrieval_p95_ms']:.0f} ms")
    if generate:
        print(f"  Generation latency: p50 {lat['generation_p50_ms']:.0f} ms · p95 {lat['generation_p95_ms']:.0f} ms"
              f"  [{lat['generation_note']}]")
    print()


def save_results(results: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RESULTS_DIR / f"{results['collection']}_{stamp}.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    return out


# Main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true",
                        help="Also generate answers, judge correctness + faithfulness (cross-model), "
                             "and measure refusal/hallucination on unanswerable questions.")
    parser.add_argument("--model", default=None,
                        help="Override the generator model (e.g. llama-3.3-70b-versatile) for an "
                             "SLM-vs-LLM ablation. Retrieval is deterministic, so contexts stay frozen "
                             "across runs - only the generator changes.")
    args = parser.parse_args()

    if args.model:
        CONFIG.llm_model = args.model   # shared singleton; generate.py reads it at call time
        print(f"  [generator overridden -> {args.model}]")

    results = run_eval(generate=args.generate)
    print_report(results, generate=args.generate)
    out = save_results(results)
    print(f"  Full results saved to {out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
