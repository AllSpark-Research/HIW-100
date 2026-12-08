"""Deterministic GPT-5.4 hybrid judge (v6.14) for HIW-100 Own-Side Gold evaluation."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from hiw100.data import build_side_content_parts, get_side_item, load_hiw100
from hiw100.metrics import JudgeConsistencyError, compute_full_report, normalize_verdict
from hiw100.prompts import (
    JUDGE_SYSTEM_BY_ROUTE,
    answer_content_for_count,
    build_judge_task_json,
    candidate_answer_blocks,
    strip_thinking_trace,
    text_length_stats,
)


def parse_judge_json(raw_text: str) -> dict[str, Any]:
    """Parse strict JSON object returned by the judge (handling fenced blocks if present)."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise JudgeConsistencyError(f"Judge output did not contain a JSON object: {text[:160]!r}")
        obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise JudgeConsistencyError("Judge output JSON must be an object")
    return obj


def _deterministic_length_specs(item: dict[str, Any]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    strict_pat = re.compile(r"(?:不少于|至少|不低于)\s*(\d+)\s*(字|词|words?)", re.I)
    approx_pats = [
        re.compile(r"(?:约|大约)\s*(\d+)\s*(字|词|words?)", re.I),
        re.compile(r"(\d+)\s*(字|词|words?)\s*(?:左右|上下)", re.I),
    ]
    range_pat = re.compile(r"(\d+)\s*(?:[-—~～至到])\s*(\d+)\s*(字|词|words?)", re.I)

    for unit in item.get("units", []):
        if unit.get("kind") != "subjective":
            continue
        blob = "\n".join(
            [
                str(unit.get("prompt") or ""),
                *[str(v) for v in unit.get("rubric_points", [])],
                *[str(v) for v in unit.get("required_concepts", [])],
            ]
        )
        strict_m = strict_pat.search(blob)
        range_m = range_pat.search(blob)
        approx_m = next((m for pat in approx_pats if (m := pat.search(blob))), None)
        if strict_m:
            target = int(strict_m.group(1))
            u_name = strict_m.group(2).lower()
            specs.append(
                {
                    "unit_id": str(unit["unit_id"]),
                    "minimum": target,
                    "metric": "word_count" if ("词" in u_name or "word" in u_name) else "cjk_chars",
                    "source": strict_m.group(0),
                }
            )
        elif approx_m:
            target = int(approx_m.group(1))
            u_name = approx_m.group(2).lower()
            minimum = (
                int(range_m.group(1))
                if range_m and range_m.group(3).lower() == u_name
                else (target * 9 + 9) // 10
            )
            specs.append(
                {
                    "unit_id": str(unit["unit_id"]),
                    "minimum": minimum,
                    "metric": "word_count" if ("词" in u_name or "word" in u_name) else "cjk_chars",
                    "source": approx_m.group(0),
                }
            )
    return specs


def enforce_length_contract(
    item: dict[str, Any],
    model_answer: str,
    verdict: dict[str, Any],
) -> dict[str, Any]:
    """Fail under-length subjective units deterministically before normalization."""
    specs = _deterministic_length_specs(item)
    raw_units = verdict.get("units")
    if not specs or not isinstance(raw_units, list):
        return verdict
    by_id = {str(u.get("unit_id") or ""): u for u in raw_units if isinstance(u, dict)}
    visible = strip_thinking_trace(model_answer)
    blocks = candidate_answer_blocks(visible)
    block_lens = [b["length"] for b in blocks]
    whole = text_length_stats(answer_content_for_count(visible))
    active = [s for s in specs if s["unit_id"] in by_id]

    for idx, spec in enumerate(active):
        if len(active) == 1 and len(block_lens) > 1:
            observed = max(int(l.get(spec["metric"], 0)) for l in block_lens)
        elif len(block_lens) >= len(active) > 1:
            observed = int(block_lens[idx].get(spec["metric"], 0))
        else:
            observed = int(whole.get(spec["metric"], 0))
        if observed < int(spec["minimum"]):
            u = by_id[spec["unit_id"]]
            u["score"] = min(int(u.get("score", 0)), 1)
            u["passed"] = False
            note = f"[Length Gate] {spec['metric']}={observed} < min {spec['minimum']} ({spec['source']})."
            u["reason"] = f"{u.get('reason', '')} {note}".strip()
    return verdict


def build_judge_messages(
    record: dict[str, Any],
    side: str,
    model_answer: str,
) -> list[dict[str, Any]]:
    """Build v6.14 route-specific messages for the GPT-5.4 hybrid judge."""
    item = get_side_item(record, side)
    task_json = build_judge_task_json(item, model_answer)
    user_parts: list[dict[str, Any]] = [{"type": "text", "text": task_json}]
    # Route 1 (objective_unit_match) is text-only; Routes 2 & 3 include ordered native images.
    if item["route"] != "objective_unit_match":
        user_parts.extend(build_side_content_parts(record, side))
    return [
        {"role": "system", "content": JUDGE_SYSTEM_BY_ROUTE[item["route"]]},
        {"role": "user", "content": user_parts},
    ]


def call_openai_chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 2048,
    temperature: float = 0.0,
    timeout: int = 180,
    retries: int = 4,
) -> str:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    payload = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err = ""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                return (obj["choices"][0]["message"].get("content") or "").strip()
        except Exception as exc:
            last_err = str(exc)
            time.sleep(2.0 * (2 ** attempt))
    raise RuntimeError(f"Judge API call failed after {retries} attempts: {last_err}")


def judge_one(
    record: dict[str, Any],
    side: str,
    model_answer: str,
    base_url: str,
    api_key: str,
    judge_model: str,
    timeout: int = 180,
) -> dict[str, Any]:
    item = get_side_item(record, side)
    visible = strip_thinking_trace(model_answer)
    if not visible:
        # Fail-closed on empty/truncated outputs without sample exclusion (Sec. 3.1)
        empty_verdict = {
            "refusal": True,
            "units": [
                {"unit_id": u["unit_id"], "score": 0, "passed": False, "reason": "Empty or truncated output."}
                for u in item["units"]
            ],
            "reason": "Empty or truncated model output (graded incorrect fail-closed).",
        }
        return normalize_verdict(item, empty_verdict)

    messages = build_judge_messages(record, side, visible)
    raw = call_openai_chat(
        base_url=base_url,
        api_key=api_key,
        model=judge_model,
        messages=messages,
        max_tokens=2048,
        temperature=0.0,
        timeout=timeout,
    )
    verdict = parse_judge_json(raw)
    verdict = enforce_length_contract(item, visible, verdict)
    return normalize_verdict(item, verdict)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HIW-100 GPT-5.4 hybrid judge (v6.14).")
    parser.add_argument("--dataset", required=True, help="Local HIW-100 Parquet path/dir or HF repo ID")
    parser.add_argument("--predictions", required=True, help="Prediction JSONL from hiw100.infer")
    parser.add_argument("--output", required=True, help="Output scores JSONL path")
    parser.add_argument("--report", default="", help="Optional path to save paired summary JSON")
    parser.add_argument("--judge-model", default="gpt-5.4-2026-03-05")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    records = load_hiw100(args.dataset)
    rec_by_id = {r["id"]: r for r in records}

    preds: list[dict[str, Any]] = [
        json.loads(ln)
        for ln in Path(args.predictions).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                if not row.get("error"):
                    cached[row["id"]] = row

    todo = [p for p in preds if p["id"] not in cached]
    print(f"[HIW-100 Judge] total={len(preds)}, cached={len(cached)}, todo={len(todo)}", flush=True)

    lock = threading.Lock()

    def _run(p: dict[str, Any]) -> dict[str, Any]:
        pair_id, side = p["id"].split(":", 1)
        rec = rec_by_id[pair_id]
        try:
            score = judge_one(
                record=rec,
                side=side,
                model_answer=str(p.get("answer") or ""),
                base_url=args.base_url,
                api_key=args.api_key,
                judge_model=args.judge_model,
                timeout=args.timeout,
            )
            return {"id": p["id"], "pair_id": pair_id, "side": side, "score": score, "error": ""}
        except Exception as exc:
            return {"id": p["id"], "pair_id": pair_id, "side": side, "score": None, "error": str(exc)}

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for idx, res in enumerate(ex.map(_run, todo), 1):
                with lock:
                    cached[res["id"]] = res
                    if idx % 10 == 0 or idx == len(todo):
                        out_path.write_text(
                            "\n".join(json.dumps(cached[k], ensure_ascii=False) for k in sorted(cached)) + "\n",
                            encoding="utf-8",
                        )
                        print(f"  [Judge] {idx}/{len(todo)} done", flush=True)

    scores_by_id = {k: v["score"] for k, v in cached.items() if v.get("score")}
    report = compute_full_report(records, scores_by_id)
    summary_txt = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        Path(args.report).write_text(summary_txt + "\n", encoding="utf-8")
    print(summary_txt)


if __name__ == "__main__":
    main()
