"""Premise Oracle Recovery Ablation CLI (Appendix Table S6: Raw Wild / +Stem / +Stem+Rel)."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from hiw100.data import build_side_content_parts, load_hiw100
from hiw100.prompts import build_premise_oracle_prompt, strip_thinking_trace

ARMS = ("raw_wild", "plus_stem", "plus_stem_and_relations")


def run_arm_item(
    record: dict[str, Any],
    arm: str,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    extra_body: dict[str, Any],
    timeout: int = 180,
) -> dict[str, Any]:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"

    prompt_txt = build_premise_oracle_prompt(
        record["instruction"],
        record["premise_oracle_stem"],
        record["premise_oracle_relations"],
        arm=arm,
    )
    img_parts = build_side_content_parts(record, side="wild")
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [*img_parts, {"type": "text", "text": prompt_txt}],
            }
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        **extra_body,
    }
    payload = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.time()
    ans = ""
    err = ""
    status = "error"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                raw = (obj["choices"][0]["message"].get("content") or "").strip()
                ans = strip_thinking_trace(raw)
                if ans:
                    status = "success"
                    err = ""
                    break
                err = "empty_content"
        except Exception as exc:
            err = str(exc)[:240]
            time.sleep(2.0 * (2 ** attempt))

    return {
        "id": f"{record['id']}:wild",
        "pair_id": record["id"],
        "side": "wild",
        "arm": arm,
        "model": model,
        "answer": ans,
        "status": status,
        "error": err,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Premise Oracle ablation on HIW-100 wild images.")
    parser.add_argument("--dataset", required=True, help="Local HIW-100 Parquet path/dir or HF repo ID")
    parser.add_argument("--output-dir", required=True, help="Directory for per-arm prediction JSONLs")
    parser.add_argument("--model", required=True)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--extra-body", default="{}")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    extra_body = json.loads(args.extra_body)
    records = load_hiw100(args.dataset)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for arm in args.arms:
        out_p = out_dir / f"{arm}.jsonl"
        cached: dict[str, dict[str, Any]] = {}
        if out_p.exists():
            for ln in out_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("status") == "success":
                        cached[r["pair_id"]] = r
        todo = [r for r in records if r["id"] not in cached]
        print(f"[Premise Oracle | {arm}] cached={len(cached)}/{len(records)}, todo={len(todo)}", flush=True)
        lock = threading.Lock()
        if todo:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [
                    ex.submit(
                        run_arm_item,
                        r,
                        arm,
                        args.base_url,
                        args.api_key,
                        args.model,
                        args.max_tokens,
                        extra_body,
                        args.timeout,
                    )
                    for r in todo
                ]
                for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    res = fut.result()
                    with lock:
                        cached[res["pair_id"]] = res
                        if i % 10 == 0 or i == len(todo):
                            out_p.write_text(
                                "\n".join(json.dumps(cached[k], ensure_ascii=False) for k in sorted(cached)) + "\n",
                                encoding="utf-8",
                            )


if __name__ == "__main__":
    main()
