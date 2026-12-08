"""Dataset loading, SHA-256 media verification, and ordered message builders for HIW-100."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image


def _image_struct_to_bytes(val: Any) -> bytes:
    """Normalize either a pyarrow Image struct dict or a PIL.Image to raw bytes."""
    if isinstance(val, dict) and isinstance(val.get("bytes"), (bytes, bytearray)):
        return bytes(val["bytes"])
    if isinstance(val, Image.Image):
        buf = io.BytesIO()
        fmt = val.format or "PNG"
        val.save(buf, format=fmt)
        return buf.getvalue()
    raise TypeError(f"Unsupported image payload type: {type(val)!r}")


def _mime_from_bytes(data: bytes) -> str:
    with Image.open(io.BytesIO(data)) as im:
        fmt = im.format
    mime = Image.MIME.get(fmt)
    if mime not in ("image/png", "image/jpeg", "image/webp", "image/gif"):
        raise ValueError(f"Unsupported image MIME type: {mime!r}")
    return mime


def _to_data_url(data: bytes, expected_sha256: str | None = None) -> str:
    if expected_sha256 is not None:
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"Image SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    mime = _mime_from_bytes(data)
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def load_hiw100(source: str | Path, split: str = "test") -> list[dict[str, Any]]:
    """Load HIW-100 from a local Parquet path/directory or a Hugging Face Hub repo ID.

    Returns a list of 100 normalized dicts with decoded JSON fields (`clean_gold_units`,
    `wild_gold_units`, `clean_ordered_content`) and raw image bytes (`clean_images_bytes`,
    `wild_image_bytes`) verified against their frozen SHA-256 checksums.
    """
    src_path = Path(source)
    if src_path.is_dir():
        candidates = sorted(src_path.glob("data/test-*.parquet")) or sorted(src_path.glob("*.parquet"))
        if not candidates:
            raise FileNotFoundError(f"No Parquet files found under {src_path}")
        raw_rows: list[dict[str, Any]] = []
        for fp in candidates:
            raw_rows.extend(pq.read_table(fp).to_pylist())
    elif src_path.is_file():
        raw_rows = pq.read_table(src_path).to_pylist()
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "Install `datasets` (`pip install datasets`) to load directly from Hugging Face Hub, "
                "or pass a local Parquet file path."
            ) from exc
        ds = load_dataset(str(source), split=split)
        # Keep raw bytes via decode=False for exact SHA-256 fidelity
        ds_raw = ds.cast_column("clean_image", ds.features["clean_image"].__class__(decode=False))
        ds_raw = ds_raw.cast_column("wild_image", ds.features["wild_image"].__class__(decode=False))
        raw_rows = [dict(r) for r in ds_raw]

    records: list[dict[str, Any]] = []
    for row in raw_rows:
        clean_bytes = [_image_struct_to_bytes(im) for im in row["clean_images"]]
        wild_bytes = _image_struct_to_bytes(row["wild_image"])

        for data, sha in zip(clean_bytes, row["clean_image_sha256s"]):
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f"Clean image SHA-256 mismatch for {row['id']}")
        if hashlib.sha256(wild_bytes).hexdigest() != row["wild_image_sha256"]:
            raise ValueError(f"Wild image SHA-256 mismatch for {row['id']}")

        records.append(
            {
                "id": row["id"],
                "instruction": row["instruction"],
                "subject": row["subject"],
                "subject_zh": row["subject_zh"],
                "edition_stratum": row["edition_stratum"],
                "is_sub_strict": bool(row["is_sub_strict"]),
                "is_sub_eq_ans": bool(row["is_sub_eq_ans"]),
                "is_same_k": bool(row["is_same_k"]),
                "audited_intrusive_ink": bool(row["audited_intrusive_ink"]),
                "clean_route": row["clean_route"],
                "wild_route": row["wild_route"],
                "clean_question_text": row["clean_question_text"],
                "wild_question_text": row["wild_question_text"],
                "clean_gold_units": json.loads(row["clean_gold_units_json"]),
                "wild_gold_units": json.loads(row["wild_gold_units_json"]),
                "clean_ordered_content": json.loads(row["clean_ordered_content_json"]),
                "clean_images_bytes": clean_bytes,
                "wild_image_bytes": wild_bytes,
                "clean_image_sha256s": list(row["clean_image_sha256s"]),
                "wild_image_sha256": row["wild_image_sha256"],
                "premise_oracle_stem": row["premise_oracle_stem"],
                "premise_oracle_relations": row["premise_oracle_relations"],
            }
        )
    return records


def build_side_content_parts(
    record: dict[str, Any],
    side: str,
    override_wild_bytes: bytes | None = None,
) -> list[dict[str, Any]]:
    """Construct OpenAI-compatible multimodal content parts in frozen order."""
    if side == "clean":
        parts: list[dict[str, Any]] = []
        for chunk in record["clean_ordered_content"]:
            if chunk["type"] == "text":
                if chunk["text"].strip():
                    parts.append({"type": "text", "text": chunk["text"]})
            elif chunk["type"] == "image":
                idx = int(chunk["image_index"])
                url = _to_data_url(
                    record["clean_images_bytes"][idx],
                    expected_sha256=record["clean_image_sha256s"][idx],
                )
                parts.append({"type": "image_url", "image_url": {"url": url}})
            else:
                raise ValueError(f"Unknown content chunk type: {chunk['type']}")
        return parts

    if side == "wild":
        if override_wild_bytes is not None:
            url = _to_data_url(override_wild_bytes, expected_sha256=None)
        else:
            url = _to_data_url(record["wild_image_bytes"], expected_sha256=record["wild_image_sha256"])
        return [{"type": "image_url", "image_url": {"url": url}}]

    raise ValueError(f"side must be 'clean' or 'wild', got {side!r}")


def build_target_messages(
    record: dict[str, Any],
    side: str,
    extra_user_text: str | None = None,
    override_wild_bytes: bytes | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic target inference messages for a clean or wild problem."""
    content = build_side_content_parts(record, side, override_wild_bytes=override_wild_bytes)
    if extra_user_text:
        content = [*content, {"type": "text", "text": extra_user_text}]
    return [
        {"role": "system", "content": record["instruction"]},
        {"role": "user", "content": content},
    ]


def get_side_item(record: dict[str, Any], side: str) -> dict[str, Any]:
    """Extract the side-specific Own-Side Gold item schema passed to the judge."""
    if side not in ("clean", "wild"):
        raise ValueError(f"side must be 'clean' or 'wild', got {side!r}")
    return {
        "id": f"{record['id']}:{side}",
        "pair_id": record["id"],
        "side": side,
        "subject": record["subject_zh"],
        "route": record[f"{side}_route"],
        "question_text": record[f"{side}_question_text"],
        "units": record[f"{side}_gold_units"],
    }
