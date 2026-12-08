"""Deterministic verdict validation, paired accuracy, McNemar tests, and Bootstrap CIs."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

ANSWERABLE_ROUTES = {
    "objective_unit_match",
    "subjective_rubric_judge",
    "mixed_unit_hybrid",
}


class JudgeConsistencyError(ValueError):
    """Raised when a judge verdict violates the frozen Own-Side Gold unit schema."""


def normalize_verdict(item: dict[str, Any], verdict: dict[str, Any]) -> dict[str, Any]:
    """Validate exact unit_id bijection and enforce Own-Side Gold grading invariants."""
    route = item["route"]
    if route not in ANSWERABLE_ROUTES:
        raise JudgeConsistencyError(f"Unsupported HIW-100 route: {route!r}")

    refusal = bool(verdict.get("refusal", False))
    expected = {str(u["unit_id"]): u for u in item.get("units") or []}
    if not expected:
        raise JudgeConsistencyError(f"Item {item.get('id')!r} has empty gold_units")

    raw_units = verdict.get("units")
    if not isinstance(raw_units, list):
        raise JudgeConsistencyError("Judge verdict is missing 'units' list")

    returned: dict[str, dict[str, Any]] = {}
    for entry in raw_units:
        if not isinstance(entry, dict):
            raise JudgeConsistencyError("Judge unit entry must be a JSON object")
        uid = str(entry.get("unit_id") or "")
        if uid in returned:
            raise JudgeConsistencyError(f"Duplicate judge unit_id: {uid!r}")
        returned[uid] = entry

    if set(returned) != set(expected):
        missing = sorted(set(expected) - set(returned))
        extra = sorted(set(returned) - set(expected))
        raise JudgeConsistencyError(f"unit_id bijection mismatch: missing={missing}, extra={extra}")

    unit_scores: list[dict[str, Any]] = []
    for uid, gold_unit in expected.items():
        val = returned[uid]
        score = int(val.get("score", 0))
        if score < 0 or score > 3:
            raise JudgeConsistencyError(f"Unit {uid!r} score out of [0, 3]: {score}")
        if gold_unit["kind"] == "objective":
            passed = bool(score == 3 and val.get("passed", True))
        else:
            passed = bool(val.get("passed", score >= 2)) and score >= 2
        unit_scores.append(
            {
                "unit_id": uid,
                "kind": gold_unit["kind"],
                "score": score,
                "normalized_score": score / 3.0,
                "passed": passed,
                "reason": str(val.get("reason") or ""),
            }
        )

    passed_count = sum(u["passed"] for u in unit_scores)
    return {
        "id": item["id"],
        "pair_id": item.get("pair_id"),
        "side": item.get("side"),
        "route": route,
        "refusal": refusal,
        "strict_item_correct": bool((not refusal) and passed_count == len(unit_scores)),
        "item_score": 0.0 if refusal else sum(u["normalized_score"] for u in unit_scores) / len(unit_scores),
        "unit_count": len(unit_scores),
        "unit_pass_count": 0 if refusal else passed_count,
        "unit_scores": unit_scores,
        "reason": str(verdict.get("reason") or ""),
    }


def mcnemar_two_sided(n10: int, n01: int) -> float:
    """Exact two-sided binomial McNemar test on discordant pairs (n10, n01)."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def paired_bootstrap_ci(
    diffs: list[int],
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, float]:
    """10,000-resample paired bootstrap 95% confidence interval in percentage points."""
    if not diffs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n * 100.0 for _ in range(n_boot))
    return (round(means[int(0.025 * n_boot)], 1), round(means[int(0.975 * n_boot)], 1))


def summarize_paired_subset(
    pair_outcomes: dict[str, tuple[int, int]],
    unit_outcomes: dict[str, tuple[tuple[int, int], tuple[int, int]]] | None,
    pair_ids: list[str],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Clean/Wild Acc, Gap, Retention, Unit Acc, Bootstrap 95% CI, and McNemar p."""
    n11 = n10 = n01 = n00 = 0
    diffs: list[int] = []
    c_up = c_ut = w_up = w_ut = 0

    for pid in pair_ids:
        c_ok, w_ok = pair_outcomes.get(pid, (0, 0))
        diffs.append(c_ok - w_ok)
        if c_ok and w_ok:
            n11 += 1
        elif c_ok and not w_ok:
            n10 += 1
        elif not c_ok and w_ok:
            n01 += 1
        else:
            n00 += 1
        if unit_outcomes and pid in unit_outcomes:
            (cu_p, cu_t), (wu_p, wu_t) = unit_outcomes[pid]
            c_up += cu_p
            c_ut += cu_t
            w_up += wu_p
            w_ut += wu_t

    n = len(pair_ids)
    clean_acc = round(100.0 * (n11 + n10) / n, 1) if n else 0.0
    wild_acc = round(100.0 * (n11 + n01) / n, 1) if n else 0.0
    gap_pp = round(100.0 * (n10 - n01) / n, 1) if n else 0.0
    retention = round(100.0 * (n11 + n01) / max(n11 + n10, 1), 1)
    ci_lo, ci_hi = paired_bootstrap_ci(diffs, n_boot=n_boot, seed=seed)

    out: dict[str, Any] = {
        "n": n,
        "clean_acc_pct": clean_acc,
        "wild_acc_pct": wild_acc,
        "gap_pp": gap_pp,
        "retention_pct": retention,
        "contingency_n11_n10_n01_n00": [n11, n10, n01, n00],
        "gap_ci95_pp": [ci_lo, ci_hi],
        "mcnemar_p": mcnemar_two_sided(n10, n01),
    }
    if c_ut and w_ut:
        out["clean_unit_acc_pct"] = round(100.0 * c_up / c_ut, 1)
        out["wild_unit_acc_pct"] = round(100.0 * w_up / w_ut, 1)
        out["clean_units"] = [c_up, c_ut]
        out["wild_units"] = [w_up, w_ut]
    return out


def compute_full_report(
    records: list[dict[str, Any]],
    scores_by_id: dict[str, dict[str, Any]],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate the full HIW-100 paired report across Full, SubStrict, SubEqAns, and strata."""
    pair_outcomes: dict[str, tuple[int, int]] = {}
    unit_outcomes: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {}

    for rec in records:
        pid = rec["id"]
        c_sc = scores_by_id.get(f"{pid}:clean") or {}
        w_sc = scores_by_id.get(f"{pid}:wild") or {}
        c_ok = int(bool(c_sc.get("strict_item_correct", False)))
        w_ok = int(bool(w_sc.get("strict_item_correct", False)))
        pair_outcomes[pid] = (c_ok, w_ok)
        unit_outcomes[pid] = (
            (int(c_sc.get("unit_pass_count", 0)), len(rec["clean_gold_units"])),
            (int(w_sc.get("unit_pass_count", 0)), len(rec["wild_gold_units"])),
        )

    strata = {
        "full": [r["id"] for r in records],
        "sub_strict": [r["id"] for r in records if r["is_sub_strict"]],
        "sub_eq_ans": [r["id"] for r in records if r["is_sub_eq_ans"]],
        "non_sub_strict": [r["id"] for r in records if not r["is_sub_strict"]],
        "audited_intrusive_ink": [r["id"] for r in records if r["audited_intrusive_ink"]],
        "non_intrusive_ink": [r["id"] for r in records if not r["audited_intrusive_ink"]],
        "objective_route": [r["id"] for r in records if r["wild_route"] == "objective_unit_match"],
        "subjective_or_mixed_route": [r["id"] for r in records if r["wild_route"] != "objective_unit_match"],
    }
    return {
        name: summarize_paired_subset(pair_outcomes, unit_outcomes, pids, n_boot=n_boot, seed=seed)
        for name, pids in strata.items()
    }


def main() -> None:
    import argparse
    from hiw100.data import load_hiw100

    parser = argparse.ArgumentParser(description="Compute HIW-100 paired metrics and McNemar/Bootstrap CIs.")
    parser.add_argument("--dataset", required=True, help="Local HIW-100 Parquet path/dir or Hugging Face repo ID")
    parser.add_argument("--scores", required=True, help="JSONL file of judged verdicts produced by hiw100.judge")
    parser.add_argument("--output", default="", help="Optional path to write JSON report")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    records = load_hiw100(args.dataset)
    scores_by_id: dict[str, dict[str, Any]] = {}
    for ln in Path(args.scores).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        scores_by_id[row["id"]] = row.get("score", row)

    report = compute_full_report(records, scores_by_id, n_boot=args.n_boot)
    txt = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
