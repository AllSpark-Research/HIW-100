"""Deterministic OpenAI-compatible inference CLI for HIW-100 (NoThink & +96K Think)."""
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

from hiw100.data import build_target_messages, load_hiw100
from hiw100.prompts import strip_thinking_trace


def infer_one(
    record: dict[str, Any],
    side: str,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    temperature: float,
    extra_body: dict[str, Any],
    timeout: int = 300,
    retries: int = 4,
) -> dict[str, Any]:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"

    messages = build_target_messages(record, side)
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        **extra_body,
    }
    payload = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.time()
    raw_content = ""
    reasoning_content = ""
    err = ""
    status = "error"

    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                msg = obj["choices"][0]["message"]
                raw_content = (msg.get("content") or "").strip()
                reasoning_content = (msg.get("reasoning_content") or "").strip()
                if raw_content:
                    status = "success"
                    err = ""
                    break
                err = "empty_content"
        except Exception as exc:
            err = str(exc)[:240]
            time.sleep(2.0 * (2 ** attempt))

    return {
        "id": f"{record['id']}:{side}",
        "pair_id": record["id"],
        "side": side,
        "model": model,
        "answer": strip_thinking_trace(raw_content),
        "raw_content": raw_content,
        "reasoning_chars": len(reasoning_content),
        "status": status,
        "error": err,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic MLLM inference on HIW-100.")
    parser.add_argument("--dataset", required=True, help="Local HIW-100 Parquet path/dir or HF repo ID")
    parser.add_argument("--output", required=True, help="Output predictions JSONL path")
    parser.add_argument("--model", required=True, help="Model name served by the endpoint")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--sides", nargs="+", default=["clean", "wild"], choices=["clean", "wild"])
    parser.add_argument("--max-tokens", type=int, default=4096, help="4096-16384 for NoThink; 98304 for +96K Think")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--extra-body", default="{}", help="Optional JSON dict merged into request body")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of pairs for smoke tests")
    args = parser.parse_args()

    extra_body = json.loads(args.extra_body)
    records = load_hiw100(args.dataset)
    if args.limit > 0:
        records = records[: args.limit]

    tasks = [(rec, side) for rec in records for side in args.sides]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cached: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                if row.get("status") == "success" and (row.get("answer") or "").strip():
                    cached[row["id"]] = row

    todo = [(rec, side) for rec, side in tasks if f"{rec['id']}:{side}" not in cached]
    print(f"[HIW-100 Infer] model={args.model}, total={len(tasks)}, cached={len(cached)}, todo={len(todo)}", flush=True)

    lock = threading.Lock()
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(
                    infer_one,
                    rec,
                    side,
                    args.base_url,
                    args.api_key,
                    args.model,
                    args.max_tokens,
                    args.temperature,
                    extra_body,
                    args.timeout,
                )
                for rec, side in todo
            ]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                res = fut.result()
                with lock:
                    cached[res["id"]] = res
                    if idx % 10 == 0 or idx == len(todo):
                        out_path.write_text(
                            "\n".join(json.dumps(cached[k], ensure_ascii=False) for k in sorted(cached)) + "\n",
                            encoding="utf-8",
                        )
                        print(f"  [Infer] {idx}/{len(todo)} done", flush=True)

    ok = sum(1 for v in cached.values() if v.get("status") == "success")
    print(f"[HIW-100 Infer] Complete: {ok}/{len(tasks)} succeeded -> {out_path}")


if __name__ == "__main__":
    main()
