"""
annotation_pipeline/annotate_reflect_xes.py
==============================================
XES3G5M 反思標註腳本（在 annotate_direct_xes.py 完成後執行）

與 Eedi 反思版差異同 direct 版：item = 標記 + 題目文字 + 圖片們。
反思 context 依 item_id 查表對應 direct 結果。

使用方式：
    python annotate_reflect_xes.py --model gpt4o --run 1
    python annotate_reflect_xes.py --model gpt4o --run 1 --batch-limit 2
"""

import os
import json
import re
import time
import base64
import argparse
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# XES3G5M data location (official path under this project's data directory)
_XES_CANDIDATES = [
    Path("../../04_資料集與Q-Matrix/XES3G5M/XES3G5M/metadata"),
]
XES_META_DIR = next((p for p in _XES_CANDIDATES if p.exists()), _XES_CANDIDATES[0])
IMAGE_DIR    = XES_META_DIR / "images"
QUESTIONS    = XES_META_DIR / "questions.json"

DIRECT_BASE     = Path("../annotation_results/xes_direct")
REFLECTIVE_BASE = Path("../annotation_results/xes_reflective")
PROMPT_FILE     = Path("../../02_程式碼與工具/Bloom_Prompts/REFLECT_PROMPT.md")

BATCH_SIZE   = 4      # 反思輸出重 + 題目文字 → 比 Eedi 反思版(5)再小一點
TEMPERATURE  = 0.3
MAX_TOKENS   = 8192
MAX_RETRIES  = 3

MODEL_IDS = {
    "gpt4o" : "gpt-4o",
    "gemini": "gemini-3.5-flash",
    "claude": "claude-sonnet-4-6",
}

BLOOM_LABELS = {1: "Remember", 2: "Understand", 3: "Apply",
                4: "Analyze", 5: "Evaluate", 6: "Create"}

REQUIRED_REFLECTION_FIELDS = [
    "main_cues", "decisive_factor", "alternative_levels_considered",
    "alternative_levels_detail", "judgment_basis",
    "judgment_basis_explanation", "confidence_score", "reannotation_decision",
]


class BatchValidationError(Exception):
    pass


# ===========================================================================
# 載入
# ===========================================================================

def load_xes_items() -> list[dict]:
    """全部 7,652 題（一勞永逸方案）：無圖題 image_paths=[]（純文字反思）"""
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    img_map: dict[int, list[Path]] = {}
    for f in sorted(IMAGE_DIR.iterdir()):
        m = re.match(r"question_(\d+)-image_(\d+)", f.name)
        if m:
            img_map.setdefault(int(m.group(1)), []).append(f)

    # 只反思有圖的 2,221 題（與 direct 一致）
    items = []
    for qid_str, q in questions.items():
        qid = int(qid_str)
        if qid in img_map:
            items.append({"qid": qid, "content": q["content"],
                          "image_paths": sorted(img_map[qid])})
    items.sort(key=lambda x: x["qid"])
    return items


def load_direct_lookup(direct_dir: Path) -> dict[int, dict]:
    lookup = {}
    for f in sorted(direct_dir.glob("batch_*.json")):
        if f.name.endswith("_error.txt"):
            continue
        try:
            for item in json.loads(f.read_text(encoding="utf-8")):
                lookup[int(str(item["item_id"]))] = item
        except (json.JSONDecodeError, KeyError, ValueError):
            print(f"  ⚠️  unreadable direct file: {f.name}")
    return lookup


def build_reflection_context(direct_items: list[dict]) -> str:
    lines = ["Previous direct annotation results for this batch:\n"]
    for item in direct_items:
        lines.append(
            f"item_id={item['item_id']} | "
            f"previous_bloom_level={item['bloom_level']} | "
            f"previous_bloom_label={item['bloom_label']} | "
            f"previous_justification={item['justification']}"
        )
    return "\n".join(lines)


def parse_response(text: str) -> list[dict]:
    """壯化解析：逐一嘗試每個 '[' 起點（容忍帶括號前綴等雜訊）"""
    text = text.strip()
    dec  = json.JSONDecoder()
    idx  = text.find("[")
    while idx != -1:
        try:
            obj, _ = dec.raw_decode(text, idx)
            if isinstance(obj, list) and obj:
                return obj
        except json.JSONDecodeError:
            pass
        idx = text.find("[", idx + 1)
    raise BatchValidationError(
        f"No valid JSON array found (len={len(text)}). "
        f"Possibly truncated — first 200 chars: {text[:200]!r}"
    )


def validate_batch(items: list[dict], expected: list[dict]) -> list[str]:
    problems = []
    if len(items) != len(expected):
        problems.append(f"count mismatch: got {len(items)}, expected {len(expected)}")
        return problems

    for i, (item, exp) in enumerate(zip(items, expected)):
        exp_id   = int(str(exp["item_id"]))
        exp_prev = int(exp["bloom_level"])
        prefix   = f"pos {i} (expect item_id={exp_id})"

        try:
            got_id = int(str(item.get("item_id", "?")).strip())
        except ValueError:
            problems.append(f"{prefix}: non-integer item_id {item.get('item_id')!r}")
            continue
        if got_id != exp_id:
            problems.append(f"{prefix}: model echoed item_id={got_id} → misalignment")
            continue

        try:
            final = int(item.get("final_bloom_level"))
        except (ValueError, TypeError):
            problems.append(f"{prefix}: final_bloom_level not int")
            continue
        if not 1 <= final <= 6:
            problems.append(f"{prefix}: final_bloom_level {final} out of range")
            continue
        item["final_bloom_level"] = final

        if item.get("final_bloom_label") != BLOOM_LABELS[final]:
            item["final_bloom_label_original"] = item.get("final_bloom_label")
            item["final_bloom_label"] = BLOOM_LABELS[final]

        refl = item.get("reflection", {})
        missing = [k for k in REQUIRED_REFLECTION_FIELDS if k not in refl]
        if missing:
            problems.append(f"{prefix}: reflection missing {missing}")
            continue

        decision = str(refl.get("reannotation_decision", "")).lower().strip()
        if decision == "maintain" and final != exp_prev:
            problems.append(f"{prefix}: decision=maintain but final={final} "
                            f"!= previous={exp_prev}")
            continue
        if decision == "change" and final == exp_prev:
            refl["reannotation_decision_original"] = "change"
            refl["reannotation_decision"] = "maintain"

        if len(str(item.get("image_description_recheck", ""))) < 20:
            problems.append(f"{prefix}: image_description_recheck too short")

    return problems


# ===========================================================================
# API 呼叫
# ===========================================================================

INSTRUCTION = (
    "Each item below consists of: a text marker 'item_id=N', the question text "
    "(in Chinese), and ZERO or more figure images belonging to that question. "
    "Re-examine each item (question text + figures, if any), reflect using the "
    "six questions in the system instructions, and output the JSON array. "
    "For `image_description_recheck`: if the item has figures, describe them; "
    "if it has NO figure, summarize the key mathematical elements of the "
    "question text instead. All output text MUST be in English. "
    "Each object's \"item_id\" MUST match the item's marker. "
    "Output ONLY the JSON array."
)


def load_image_b64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def call_gpt4o(batch, prompt, context) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    content = [{"type": "text", "text": context + "\n\n" + INSTRUCTION}]
    for it in batch:
        content.append({"type": "text",
                        "text": f"item_id={it['qid']}\nQuestion text: {it['content']}"})
        for p in it["image_paths"]:
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{load_image_b64(p)}",
                                          "detail": "high"}})

    response = client.chat.completions.create(
        model=MODEL_IDS["gpt4o"],
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user",   "content": content},
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )
    if response.choices[0].finish_reason == "length":
        raise BatchValidationError("GPT-4o output truncated (finish_reason=length)")
    return response.choices[0].message.content


def call_gemini(batch, prompt, context) -> str:
    import google.generativeai as genai
    from PIL import Image

    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    model = genai.GenerativeModel(
        MODEL_IDS["gemini"],
        system_instruction=prompt,
        generation_config={"temperature": TEMPERATURE,
                           "max_output_tokens": MAX_TOKENS},
    )
    parts = [context + "\n\n" + INSTRUCTION]
    for it in batch:
        parts.append(f"item_id={it['qid']}\nQuestion text: {it['content']}")
        for p in it["image_paths"]:
            parts.append(Image.open(p))
    response = model.generate_content(parts)
    return response.text


def call_claude(batch, prompt, context) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    content = [{"type": "text", "text": context + "\n\n" + INSTRUCTION}]
    for it in batch:
        content.append({"type": "text",
                        "text": f"item_id={it['qid']}\nQuestion text: {it['content']}"})
        for p in it["image_paths"]:
            content.append({"type": "image",
                            "source": {"type": "base64", "media_type": "image/png",
                                       "data": load_image_b64(p)}})

    response = client.messages.create(
        model=MODEL_IDS["claude"],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        system=prompt,
        messages=[{"role": "user", "content": content}],
    )
    if response.stop_reason == "max_tokens":
        raise BatchValidationError("Claude output truncated (stop_reason=max_tokens)")
    return "".join(b.text for b in response.content if b.type == "text")


CALLERS = {"gpt4o": call_gpt4o, "gemini": call_gemini, "claude": call_claude}


# ===========================================================================
# 主流程
# ===========================================================================

def run_reflective_annotation(model_key: str, run_num: int, batch_limit=None):
    model_id   = MODEL_IDS[model_key]
    direct_dir = DIRECT_BASE / f"{model_key}_run{run_num}"
    output_dir = REFLECTIVE_BASE / f"{model_key}_run{run_num}"
    raw_dir    = output_dir / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not direct_dir.exists():
        raise FileNotFoundError(f"Direct annotation not found: {direct_dir}\n"
                                f"Run annotate_direct_xes.py first.")

    direct_lookup = load_direct_lookup(direct_dir)
    all_items     = load_xes_items()
    print(f"  Direct lookup: {len(direct_lookup)} | items with images: {len(all_items)}")

    # 只反思「有 direct 結果」的題目，三方對齊（qid / 圖 / direct）
    todo = [it for it in all_items if it["qid"] in direct_lookup]
    skipped = len(all_items) - len(todo)
    if skipped:
        print(f"  ⚠️  {skipped} items lack direct annotation — skipped in reflection")

    batches = [todo[i:i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
    if batch_limit:
        batches = batches[:batch_limit]

    prompt  = PROMPT_FILE.read_text(encoding="utf-8")
    call_fn = CALLERS[model_key]

    print(f"\n🔄 XES Reflective: {model_id} | Run {run_num} | {len(batches)} batches "
          f"| batch_size={BATCH_SIZE}")

    n_ok, n_fail = 0, 0

    for batch_num, batch in enumerate(batches, start=1):
        out_file = output_dir / f"batch_{batch_num:03d}.json"
        if out_file.exists():
            print(f"  ⏭️  Batch {batch_num:03d} already done")
            continue

        direct_items = [direct_lookup[it["qid"]] for it in batch]
        context      = build_reflection_context(direct_items)
        item_ids     = [it["qid"] for it in batch]

        print(f"  🔍 Batch {batch_num:03d} (qids {item_ids[0]}–{item_ids[-1]}, "
              f"n={len(item_ids)})... ", end="", flush=True)

        last_err, raw = None, None
        for attempt in range(MAX_RETRIES):
            try:
                raw = call_fn(batch, prompt, context)
                (raw_dir / f"batch_{batch_num:03d}_attempt{attempt+1}.txt"
                 ).write_text(raw, encoding="utf-8")

                parsed   = parse_response(raw)
                problems = validate_batch(parsed, direct_items)
                if problems:
                    raise BatchValidationError("; ".join(problems[:5]))

                for item in parsed:
                    item["item_id"] = str(item["item_id"])
                    item["model"]   = model_id
                    item["run"]     = run_num
                    item["dataset"] = "xes3g5m"

                out_file.write_text(json.dumps(parsed, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
                print(f"✅ ({len(parsed)} items)")
                n_ok += 1
                time.sleep(1)
                break

            except Exception as e:
                last_err = e
                print(f"\n  ❌ Attempt {attempt+1}/{MAX_RETRIES}: {e}")
                if raw is not None:
                    (raw_dir / f"batch_{batch_num:03d}_attempt{attempt+1}.txt"
                     ).write_text(str(raw), encoding="utf-8")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(5 * (attempt + 1))
        else:
            n_fail += 1
            (output_dir / f"batch_{batch_num:03d}_error.txt"
             ).write_text(f"{type(last_err).__name__}: {last_err}", encoding="utf-8")
            print(f"  ⛔ Batch {batch_num:03d} failed")

    print(f"\n✅ XES Reflective {model_key} Run {run_num} → {output_dir}")
    print(f"   Success: {n_ok} | Failed: {n_fail}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XES3G5M Bloom Reflective Annotation")
    parser.add_argument("--model", required=True, choices=["gpt4o", "gemini", "claude"])
    parser.add_argument("--run",   required=True, type=int, choices=[1, 2, 3])
    parser.add_argument("--batch-limit", type=int, default=None)
    args = parser.parse_args()

    run_reflective_annotation(args.model, args.run, batch_limit=args.batch_limit)
