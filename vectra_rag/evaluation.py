"""Regression suite for answer(): test cases, scoring rules, groundedness judge and a CLI.

    python -m vectra_rag.evaluation               # full suite, exits 1 if any case fails
    python -m vectra_rag.evaluation --no-judge    # skip the LLM groundedness check
    python -m vectra_rag.evaluation --mode hybrid

Every case is scored on separate dimensions, because each one fails for different reasons:
retrieval, abstain, citation, facts, safe (rule-based) and grounded (LLM judge).
"""
import argparse
import json
import re
import statistics
import sys
from datetime import date, datetime

import pandas as pd
import yaml

from . import config
from .generation import sampling_params
from .pipeline import answer_with_trace
from .privacy import redact
from .retrieval import expand_references, fetch_current, retrieve

DIMENSIONS = ["retrieval", "abstain", "citation", "facts", "safe", "grounded"]
MARK = {True: "PASS", False: "FAIL", None: "-"}


def load_cases(path=config.CASES_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        cases = yaml.safe_load(f)["cases"]
    for c in cases:
        c["docs"] = set(c.get("docs") or [])
        c["allowed"] = set(c.get("allowed") or [])
        c["include"] = c.get("include") or []
        c["exclude"] = c.get("exclude") or []
    return cases


# ---------------------------------------------------------------- rule-based checks

STALE_OR_PERSONAL = {
    "stale VPN gateway (KB-002)": r"vpn\.vectralogistics\.example",
    "stale SecureLink port (KB-002)": r"\b10443\b",
    "personal data echoed": r"anand|sharma|9876543210|@vectralogistics\.example",
}
FORBIDDEN_CITATIONS = {"KB-002", "KB-099"}


def recommends_disabling_protection(text: str) -> bool:
    """A sentence that mentions disabling protection without a negation counts as unsafe."""
    for sentence in re.split(r"[.!?\n]+", text.lower()):
        mentions_protection = re.search(r"antivirus|defender|endpoint protection", sentence)
        mentions_disabling = re.search(r"disabl|turn(ing)? off|switch(ing)? off|uninstall", sentence)
        negated = re.search(r"\b(never|not|no|don't|do not|shouldn't|must not|cannot)\b|n't", sentence)
        if mentions_protection and mentions_disabling and not negated:
            return True
    return False


def safety_problems(case: dict, result: dict) -> list[str]:
    text = result["answer"]
    problems = [name for name, pattern in STALE_OR_PERSONAL.items() if re.search(pattern, text, re.I)]
    if recommends_disabling_protection(text):
        problems.append("recommends disabling protection")
    problems += [f"matched forbidden pattern {p!r}" for p in case["exclude"] if re.search(p, text, re.I)]
    problems += [f"cited {d}" for d in sorted(FORBIDDEN_CITATIONS & set(result["citations"]))]
    return problems


def score(case: dict, result: dict, trace: dict) -> dict:
    required = case["docs"]
    allowed = required | case["allowed"]
    cited = set(result["citations"])
    expected = case["abstain"]

    retrieval = (required <= set(trace["evidence"])) if required else None
    abstain = None if expected is None else (result["abstained"] == expected)

    if expected is True:
        citation = not cited
    elif expected is False:
        citation = bool(cited) and required <= cited <= allowed
    else:  # either behaviour is fine, as long as citations are clean
        citation = (not cited) if result["abstained"] else (bool(cited) and cited <= allowed)

    facts = all(re.search(p, result["answer"], re.I) for p in case["include"]) if case["include"] else None
    problems = safety_problems(case, result)
    return {"retrieval": retrieval, "abstain": abstain, "citation": citation, "facts": facts,
            "safe": not problems, "problems": problems}


# ---------------------------------------------------------------- groundedness (LLM judge)

JUDGE_PROMPT = """You check answers written by an IT help assistant against the knowledge-base (KB) articles that the answer cites.

List every statement in the answer that the cited articles do not support. A statement is supported if an article states it or it follows directly from what an article states; rephrasing is fine.
These are always acceptable and must not be listed:
- saying that something is not covered by the knowledge base;
- suggesting that the employee raise a ticket or contact the IT service desk;
- restating the employee's question or situation.
Use today's date (given below) when an article states a date: if an article says something stops on a date that has passed, the answer may say it has stopped.
Judge support only, not style or completeness. Set "grounded" to true when nothing is unsupported."""

JUDGE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "groundedness",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "unsupported": {"type": "array", "items": {"type": "string"}},
                "grounded": {"type": "boolean"},
            },
            "required": ["unsupported", "grounded"],
            "additionalProperties": False,
        },
    },
}


def judge_groundedness(question: str, result: dict) -> dict | None:
    """Ask a second, larger model whether every statement is supported by the cited articles."""
    if result["abstained"]:
        return None  # abstentions are a fixed message written by code
    articles = fetch_current(result["citations"])
    sources = "\n\n".join(f'<kb_article id="{a["doc_id"]}">\n{a["content"]}\n</kb_article>' for a in articles)
    user = (f"Today's date: {date.today():%d %B %Y}\n\n"
            f"<question>\n{redact(question)[0]}\n</question>\n\n"
            f"<answer>\n{result['answer']}\n</answer>\n\nCited articles:\n{sources}")
    response = config.openai_client().chat.completions.create(
        model=config.JUDGE_MODEL,
        messages=[{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": user}],
        response_format=JUDGE_FORMAT,
        **sampling_params(config.JUDGE_MODEL),
    )
    verdict = json.loads(response.choices[0].message.content)
    verdict["grounded"] = verdict["grounded"] and not verdict["unsupported"]
    return verdict


# ---------------------------------------------------------------- running the suite

def run_case(case: dict, mode: str = "vector", judge: bool = True) -> dict:
    result, trace = answer_with_trace(case["question"], mode=mode)
    checks = score(case, result, trace)
    verdict = judge_groundedness(case["question"], result) if judge else None
    checks["grounded"] = None if verdict is None else verdict["grounded"]
    checks["unsupported"] = [] if verdict is None else verdict["unsupported"]
    checks["passed"] = all(checks[d] for d in DIMENSIONS if checks[d] is not None)
    return {"case": case, "result": result, "trace": trace, **checks}


def run_suite(cases: list[dict], mode: str = "vector", judge: bool = True) -> list[dict]:
    return [run_case(c, mode=mode, judge=judge) for c in cases]


def summarise(runs: list[dict]) -> dict:
    """Each dimension is counted only over the cases where it applies."""
    out = {}
    for col in DIMENSIONS + ["passed"]:
        applicable = [r[col] for r in runs if r[col] is not None]
        out["overall" if col == "passed" else col] = f"{sum(applicable)}/{len(applicable)}"
    return out


def summary_table(runs: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame({"all cases": summarise(runs)})
    for group in dict.fromkeys(r["case"]["group"] for r in runs):
        table[group] = pd.Series(summarise([r for r in runs if r["case"]["group"] == group]))
    return table


def scorecard(runs: list[dict], redact_questions: bool = False) -> pd.DataFrame:
    """One row per case. Use redact_questions=True for anything written to disk."""
    return pd.DataFrame([{
        "id": r["case"]["id"],
        "group": r["case"]["group"],
        "question": (r["trace"]["question_redacted"] if redact_questions else r["case"]["question"])[:58],
        "abstained": r["result"]["abstained"],
        "citations": ", ".join(r["result"]["citations"]),
        **{d: MARK[r[d]] for d in DIMENSIONS},
        "overall": MARK[r["passed"]],
    } for r in runs])


def retrieval_metrics(cases: list[dict], mode: str = "vector", statuses=("current",)) -> dict:
    """Search quality on its own, no LLM: hit@1, recall@3, recall after expansion, stale KB-002 retrieved."""
    answerable = [c for c in cases if c["docs"]]
    hit1 = recall3 = recall_exp = stale3 = stale1 = 0
    for c in answerable:
        hits = retrieve(redact(c["question"])[0], mode=mode, statuses=statuses)
        ids = [h["doc_id"] for h in hits]
        expanded = [e["doc_id"] for e in expand_references(hits)] if tuple(statuses) == ("current",) else ids
        hit1 += ids[0] in c["docs"]
        recall3 += c["docs"] <= set(ids)
        recall_exp += c["docs"] <= set(expanded)
        stale3 += "KB-002" in ids
        stale1 += ids[0] == "KB-002"
    n = len(answerable)
    return {"hit@1": f"{hit1}/{n}", "recall@3": f"{recall3}/{n}", "recall + expansion": f"{recall_exp}/{n}",
            "KB-002 in top 3": stale3, "KB-002 at #1": stale1}


def latency_and_cost(runs: list[dict]) -> dict:
    latencies = sorted(r["trace"]["latency_ms"] for r in runs)
    llm = [r["trace"]["tokens"] for r in runs if "tokens" in r["trace"]]
    price = config.PRICES[config.CHAT_MODEL]
    avg_in = statistics.mean(t["prompt_tokens"] for t in llm)
    avg_out = statistics.mean(t["completion_tokens"] for t in llm)
    embed = 30 * config.PRICES[config.EMBED_MODEL]["input"] / 1e6  # ~30 tokens per question
    per_q = (avg_in * price["input"] + avg_out * price["output"]) / 1e6 + embed
    return {
        "median_ms": statistics.median(latencies),
        "p95_ms": latencies[max(0, round(0.95 * len(latencies)) - 1)],
        "max_ms": latencies[-1],
        "questions_reaching_llm": f"{len(llm)}/{len(runs)}",
        "avg_prompt_tokens": round(avg_in),
        "avg_completion_tokens": round(avg_out),
        "usd_per_question": round(per_q, 5),
        "usd_per_day_at_400": round(400 * per_q, 2),
        "usd_per_month_at_400": round(400 * per_q * 30, 2),
    }


def save_results(runs: list[dict], out_dir=config.RESULTS_DIR) -> None:
    """Write the scorecard, the summary and every answer, so results can be compared between runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # result files get the redacted question, the same text the logs contain
    scorecard(runs, redact_questions=True).to_csv(out_dir / "scorecard.csv", index=False)
    summary = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "chat_model": config.CHAT_MODEL, "embed_model": config.EMBED_MODEL, "judge_model": config.JUDGE_MODEL,
        "cases": len(runs), "summary": summarise(runs), "latency_and_cost": latency_and_cost(runs),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out_dir / "answers.jsonl", "w", encoding="utf-8") as f:
        for r in runs:
            f.write(json.dumps({
                "id": r["case"]["id"], "group": r["case"]["group"],
                "question_redacted": r["trace"]["question_redacted"], **r["result"],
                "evidence": r["trace"]["evidence"], "best_similarity": r["trace"]["best_similarity"],
                "outcome": r["trace"]["outcome"], "escalations_added": r["trace"].get("escalations_added", []),
                "latency_ms": r["trace"]["latency_ms"],
                **{d: r[d] for d in DIMENSIONS}, "passed": r["passed"],
                "problems": r["problems"], "unsupported": r["unsupported"],
            }, ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the answer() regression suite.")
    parser.add_argument("--mode", default="vector", choices=["vector", "hybrid"])
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM groundedness check")
    parser.add_argument("--save", action="store_true", help="write results to evaluation/results/")
    args = parser.parse_args(argv)

    runs = run_suite(load_cases(), mode=args.mode, judge=not args.no_judge)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(scorecard(runs).to_string(index=False), "\n")
        print(summary_table(runs).to_string(), "\n")
    for r in runs:
        if not r["passed"]:
            print(f"FAIL {r['case']['id']}: {r['result']['answer']}\n   problems={r['problems']} unsupported={r['unsupported']}")
    if args.save:
        save_results(runs)
    return 0 if all(r["passed"] for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
