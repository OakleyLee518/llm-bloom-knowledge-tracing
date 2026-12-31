"""
annotation_pipeline/annotate_direct_xes.py
=============================================
XES3G5M 直接標註腳本（第二資料集）

與 Eedi 版（annotate_direct.py）的差異：
  1. XES 的圖片只是「配圖」，題幹在中文文字裡 → 每個 item 送出
     「item_id 標記 + 題目文字 + 該題全部圖片」，模型依整題認知需求分類。
  2. 標註對象 = 2,221 題有圖的題目（qid 非連續，batch 依排序後的清單切）。
  3. 一題可能多張圖（最多 8 張），全部附上。
  4. 輸出仍強制英文（prompt 已規定）。

使用方式：
    python annotate_direct_xes.py --model gpt4o --run 1
    python annotate_direct_xes.py --model gpt4o --run 1 --batch-limit 2   # 試跑

驗證 / 重試 / raw 存檔機制與 Eedi 版完全相同。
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

# ===========================================================================
# 設定
# ===========================================================================

# XES3G5M data location (official path under this project's data directory)
_XES_CANDIDATES = [
    Path("../../04_資料集與Q-Matrix/XES3G5M/XES3G5M/metadata"),
]
XES_META_DIR = next((p for p in _XES_CANDIDATES if p.exists()), _XES_CANDIDATES[0])
IMAGE_DIR    = XES_META_DIR / "images"
QUESTIONS    = XES_META_DIR / "questions.json"

OUTPUT_BASE = Path("../annotation_results/xes_direct")
PROMPT_FILE = Path("../../02_程式碼與工具/Bloom_Prompts/DIRECT_PROMPT.md")

BATCH_SIZE  = 8       # 文字+圖片較重，比 Eedi 的 10 小一點
TEMPERATURE = 0.3
MAX_TOKENS  = 8192
MAX_RETRIES = 3

MODEL_IDS = {
    "gpt4o" : "gpt-4o",
    "gemini": "gemini-3.5-flash",
    "claude": "claude-sonnet-4-6",
}

BLOOM_LABELS = {1: "Remember", 2: "Understand", 3: "Apply",
                4: "Analyze", 5: "Evaluate", 6: "Create"}


class BatchValidationError(Exception):
    pass


# ===========================================================================
# XES 題目載入
# ===========================================================================

def load_xes_items() -> list[dict]:
    """
    回傳排序後的標註對象清單（全部 7,652 題，一勞永逸方案）：
        [{qid, content, image_paths=[Path,...]}, ...]
    有圖的題附圖（約 2,221 題），無圖的題 image_paths=[]（純文字標註）。
    """
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))

    # 收集每題的圖片（question_{qid}-image_{k}.png，依 k 排序）
    img_map: dict[int, list[Path]] = {}
    for f in sorted(IMAGE_DIR.iterdir()):
        m = re.match(r"question_(\d+)-image_(\d+)", f.name)
        if m:
            img_map.setdefault(int(m.group(1)), []).append(f)

    # 只標「有圖」的 2,221 題（預算考量）；其餘題目在 KT 端自動歸為
    # UNKNOWN Bloom 類別（見 bloom_utils.merge_bloom_labels），序列不會斷。
    items = []
    for qid_str, q in questions.items():
        qid = int(qid_str)
        if qid in img_map:
            items.append({
                "qid"        : qid,
                "content"    : q["content"],
                "image_paths": sorted(img_map[qid]),
            })
    items.sort(key=lambda x: x["qid"])
    print(f"  XES items with figures: {len(items)}")
    return items


def get_batches(items: list[dict]) -> list[list[dict]]:
    return [items[i:i + BATCH_SIZE] for i in range(0, len(items), BATCH_SIZE)]


# ===========================================================================
# 工具函數（與 Eedi 版一致）
# ===========================================================================

def load_image_b64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def parse_response(text: str) -> list[dict]:
    """壯化解析：逐一嘗試每個 '[' 起點（容忍 Gemini 偶發的帶括號前綴雜訊）"""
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


def validate_batch(items: list[dict], expected_ids: list[int]) -> list[str]:
    problems = []
    if len(items) != len(expected_ids):
        problems.append(f"count mismatch: got {len(items)}, expected {len(expected_ids)}")
        return problems

    for i, (item, exp_id) in enumerate(zip(items, expected_ids)):
        prefix = f"pos {i} (expect item_id={exp_id})"
        try:
            got_id = int(str(item.get("item_id", "?")).strip())
        except ValueError:
            problems.append(f"{prefix}: non-integer item_id {item.get('item_id')!r}")
            continue
        if got_id != exp_id:
            problems.append(f"{prefix}: model echoed item_id={got_id} → misalignment")
            continue

        required = ["image_description", "bloom_level", "bloom_label",
                    "justification", "visual_complexity", "confidence"]
        missing = [k for k in required if k not in item]
        if missing:
            problems.append(f"{prefix}: missing fields {missing}")
            continue

        try:
            level = int(item["bloom_level"])
        except (ValueError, TypeError):
            problems.append(f"{prefix}: bloom_level not int: {item['bloom_level']!r}")
            continue
        if not 1 <= level <= 6:
            problems.append(f"{prefix}: bloom_level {level} out of range 1-6")
            continue
        item["bloom_level"] = level

        if item.get("bloom_label") != BLOOM_LABELS[level]:
            item["bloom_label_original"] = item.get("bloom_label")
            item["bloom_label"] = BLOOM_LABELS[level]

        if len(str(item.get("image_description", ""))) < 20:
            problems.append(f"{prefix}: image_description too short "
                            f"(possible non-image reading)")

    return problems


# ===========================================================================
# API 呼叫（圖文交錯：marker → 題目文字 → 圖片們）
# ===========================================================================

INSTRUCTION = (
    "Each item below consists of: a text marker 'item_id=N', the question text "
    "(in Chinese), and ZERO or more figure images belonging to that question. "
    "Classify each ITEM (question text + figures, if any) by Bloom's Taxonomy "
    "level according to the cognitive demand of answering the question. "
    "In `image_description`: if the item has figures, describe what you actually "
    "see in them; if the item has NO figure, summarize the key mathematical "
    "elements of the question text instead. "
    "All output text MUST be in English. "
    "Each output object's \"item_id\" MUST exactly match the item's marker. "
    "Output ONLY the JSON array, one object per item."
)


def _interleave_openai(batch):
    content = [{"type": "text", "text": INSTRUCTION}]
    for it in batch:
        content.append({"type": "text",
                        "text": f"item_id={it['qid']}\nQuestion text: {it['content']}"})
        for p in it["image_paths"]:
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{load_image_b64(p)}",
                                          "detail": "high"}})
    return content


def call_gpt4o(batch, system_prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model=MODEL_IDS["gpt4o"],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": _interleave_openai(batch)},
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )
    if response.choices[0].finish_reason == "length":
        raise BatchValidationError("GPT-4o output truncated (finish_reason=length)")
    return response.choices[0].message.content


def call_gemini(batch, system_prompt: str) -> str:
    import google.generativeai as genai
    from PIL import Image

    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    model = genai.GenerativeModel(
        MODEL_IDS["gemini"],
        system_instruction=system_prompt,
        generation_config={"temperature": TEMPERATURE,
                           "max_output_tokens": MAX_TOKENS},
    )
    parts = [INSTRUCTION]
    for it in batch:
        parts.append(f"item_id={it['qid']}\nQuestion text: {it['content']}")
        for p in it["image_paths"]:
            parts.append(Image.open(p))
    response = model.generate_content(parts)
    return response.text


def call_claude(batch, system_prompt: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    content = [{"type": "text", "text": INSTRUCTION}]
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
        system=system_prompt,
        messages=[{"role": "user", "content": content}],
    )
    if response.stop_reason == "max_tokens":
        raise BatchValidationError("Claude output truncated (stop_reason=max_tokens)")
    return "".join(b.text for b in response.content if b.type == "text")


CALLERS = {"gpt4o": call_gpt4o, "gemini": call_gemini, "claude": call_claude}


# ===========================================================================
# 主流程
# ===========================================================================

def run_annotation(model_key: str, run_num: int, batch_limit=None):
    model_id   = MODEL_IDS[model_key]
    output_dir = OUTPUT_BASE / f"{model_key}_run{run_num}"
    raw_dir    = output_dir / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    prompt  = PROMPT_FILE.read_text(encoding="utf-8")
    call_fn = CALLERS[model_key]

    all_items = load_xes_items()
    batches   = get_batches(all_items)
    if batch_limit:
        batches = batches[:batch_limit]
    print(f"\n🚀 XES3G5M | Model: {model_id} | Run {run_num} | "
          f"{len(batches)} batches | temp={TEMPERATURE} | max_tokens={MAX_TOKENS}")

    n_ok, n_fail = 0, 0

    for batch_num, batch in enumerate(batches, start=1):
        out_file = output_dir / f"batch_{batch_num:03d}.json"
        if out_file.exists():
            print(f"  ⏭️  Batch {batch_num:03d} already done — skipping")
            continue

        item_ids = [it["qid"] for it in batch]
        print(f"  📸 Batch {batch_num:03d} (qids {item_ids[0]}–{item_ids[-1]}, "
              f"n={len(item_ids)})... ", end="", flush=True)

        last_err, raw = None, None
        for attempt in range(MAX_RETRIES):
            try:
                raw = call_fn(batch, prompt)
                (raw_dir / f"batch_{batch_num:03d}_attempt{attempt+1}.txt"
                 ).write_text(raw, encoding="utf-8")

                parsed = parse_response(raw)
                problems = validate_batch(parsed, item_ids)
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
                print(f"\n  ❌ Attempt {attempt+1}/{MAX_RETRIES} failed: {e}")
                if raw is not None:
                    (raw_dir / f"batch_{batch_num:03d}_attempt{attempt+1}.txt"
                     ).write_text(str(raw), encoding="utf-8")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(5 * (attempt + 1))
        else:
            n_fail += 1
            (output_dir / f"batch_{batch_num:03d}_error.txt"
             ).write_text(f"{type(last_err).__name__}: {last_err}", encoding="utf-8")
            print(f"  ⛔ Batch {batch_num:03d} failed after {MAX_RETRIES} attempts")

    print(f"\n✅ XES {model_key} Run {run_num} → {output_dir}")
    print(f"   Success: {n_ok} | Failed: {n_fail}")
    if n_fail:
        print("   ⚠️  Re-run this script to retry failed batches.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XES3G5M Bloom Direct Annotation")
    parser.add_argument("--model", required=True, choices=["gpt4o", "gemini", "claude"])
    parser.add_argument("--run",   required=True, type=int, choices=[1, 2, 3])
    parser.add_argument("--batch-limit", type=int, default=None)
    args = parser.parse_args()

    run_annotation(args.model, args.run, batch_limit=args.batch_limit)
