"""
annotation_pipeline/annotate_direct.py
==========================================
直接標註腳本：GPT-4o / Gemini 3.5 Flash / Claude Sonnet 4.6

使用方式：
    python annotate_direct.py --model gpt4o --run 1
    python annotate_direct.py --model gemini --run 2
    python annotate_direct.py --model claude --run 3

環境變數（在 .env 檔案設定）：
    OPENAI_API_KEY=...
    GOOGLE_API_KEY=...
    ANTHROPIC_API_KEY=...

v3 修正重點（2026-07-02 code review）：
  [A4] item_id 不再靠位置對齊——每張圖前插入 "item_id=N" 文字標記，
       模型必須回傳相同 item_id，數量與 ID 逐一核對，不符即重試。
  [A4] 缺圖時 item_ids 與 image_paths 同步過濾。
  [A5] max_tokens 提高到 8192；JSON 解析壯化（取第一個 [ 到最後一個 ]）。
  [A6] validate_item() 失敗視為該 batch 失敗並重試，不再默默存檔。
  [B3] 三個模型 temperature 統一 0.3。
  [新] 每次 API 回應（成功或失敗）皆存 raw 檔，供事後稽核與除錯。
"""

import os
import json
import time
import base64
import argparse
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ===========================================================================
# 設定
# ===========================================================================

IMAGE_DIR   = Path("../data/data/images")                         # 948 張 jpg
OUTPUT_BASE = Path("../annotation_results/direct")
PROMPT_FILE = Path("../../02_程式碼與工具/Bloom_Prompts/DIRECT_PROMPT.md")
BATCH_SIZE  = 10
TOTAL_ITEMS = 948
TEMPERATURE = 0.3     # 統一三模型（B3）
MAX_TOKENS  = 8192    # 防截斷（A5）
MAX_RETRIES = 3

MODEL_IDS = {
    "gpt4o" : "gpt-4o",
    "gemini": "gemini-3.5-flash",
    "claude": "claude-sonnet-4-6",
}

BLOOM_LABELS = {1: "Remember", 2: "Understand", 3: "Apply",
                4: "Analyze", 5: "Evaluate", 6: "Create"}


class BatchValidationError(Exception):
    """Batch 層級驗證失敗（數量不符 / ID 不符 / 欄位不合法）→ 觸發重試"""
    pass


# ===========================================================================
# 工具函數
# ===========================================================================

def load_image_b64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def load_prompt() -> str:
    return PROMPT_FILE.read_text(encoding="utf-8")


def get_batch_ids(batch_num: int) -> list[int]:
    start = (batch_num - 1) * BATCH_SIZE
    end   = min(start + BATCH_SIZE, TOTAL_ITEMS)
    return list(range(start, end))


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


def validate_batch(items: list[dict], expected_ids: list[int]) -> list[str]:
    """
    整批驗證（A4 + A6）。回傳問題清單；非空即代表驗證失敗。
    """
    problems = []

    # 1. 數量必須一致
    if len(items) != len(expected_ids):
        problems.append(f"count mismatch: got {len(items)} items, expected {len(expected_ids)}")
        return problems  # 數量不對就不必逐項檢查

    for i, (item, exp_id) in enumerate(zip(items, expected_ids)):
        prefix = f"pos {i} (expect item_id={exp_id})"

        # 2. item_id 必須與注入的 ID 一致（模型看得到 "item_id=N" 標記）
        try:
            got_id = int(str(item.get("item_id", "?")).strip())
        except ValueError:
            problems.append(f"{prefix}: non-integer item_id {item.get('item_id')!r}")
            continue
        if got_id != exp_id:
            problems.append(f"{prefix}: model echoed item_id={got_id} → misalignment")
            continue

        # 3. 必要欄位
        required = ["image_description", "bloom_level", "bloom_label",
                    "justification", "visual_complexity", "confidence"]
        missing = [k for k in required if k not in item]
        if missing:
            problems.append(f"{prefix}: missing fields {missing}")
            continue

        # 4. bloom_level 合法性（容忍字串數字，就地轉 int）
        try:
            level = int(item["bloom_level"])
        except (ValueError, TypeError):
            problems.append(f"{prefix}: bloom_level not int: {item['bloom_level']!r}")
            continue
        if not 1 <= level <= 6:
            problems.append(f"{prefix}: bloom_level {level} out of range 1-6")
            continue
        item["bloom_level"] = level

        # 5. label 與 level 一致（不一致以 level 為準並修正，記錄下來）
        if item.get("bloom_label") != BLOOM_LABELS[level]:
            item["bloom_label_original"] = item.get("bloom_label")
            item["bloom_label"] = BLOOM_LABELS[level]

        # 6. 讀圖驗證：描述太短視為可能沒讀圖（A6，這次是硬性擋下）
        if len(str(item.get("image_description", ""))) < 20:
            problems.append(f"{prefix}: image_description too short "
                            f"(possible non-image reading): {item.get('image_description')!r}")

    return problems


# ===========================================================================
# API 呼叫函數（A4：圖文交錯，每張圖前注入 item_id 標記）
# ===========================================================================

INSTRUCTION = (
    "Each image below is preceded by a text marker of the form 'item_id=N'. "
    "Classify each image by Bloom's Taxonomy level following the system instructions. "
    "In your output JSON array, each object's \"item_id\" field MUST exactly match "
    "the marker of the corresponding image. Output ONLY the JSON array."
)


def call_gpt4o(image_paths: list[Path], item_ids: list[int], system_prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    content = [{"type": "text", "text": INSTRUCTION}]
    for img_path, iid in zip(image_paths, item_ids):
        content.append({"type": "text", "text": f"item_id={iid}"})
        b64 = load_image_b64(img_path)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}
        })

    response = client.chat.completions.create(
        model=MODEL_IDS["gpt4o"],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": content},
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )
    finish = response.choices[0].finish_reason
    if finish == "length":
        raise BatchValidationError("GPT-4o output truncated (finish_reason=length)")
    return response.choices[0].message.content


def call_gemini(image_paths: list[Path], item_ids: list[int], system_prompt: str) -> str:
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
    for img_path, iid in zip(image_paths, item_ids):
        parts.append(f"item_id={iid}")
        parts.append(Image.open(img_path))

    response = model.generate_content(parts)
    return response.text


def call_claude(image_paths: list[Path], item_ids: list[int], system_prompt: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    content = [{"type": "text", "text": INSTRUCTION}]
    for img_path, iid in zip(image_paths, item_ids):
        content.append({"type": "text", "text": f"item_id={iid}"})
        b64 = load_image_b64(img_path)
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}
        })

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


CALLERS = {
    "gpt4o" : call_gpt4o,
    "gemini": call_gemini,
    "claude": call_claude,
}


# ===========================================================================
# 主流程
# ===========================================================================

def run_annotation(model_key: str, run_num: int,
                   batch_limit: int | None = None):
    """batch_limit: 只跑前 N 個 batch（供 smoke test 用）"""
    model_id   = MODEL_IDS[model_key]
    output_dir = OUTPUT_BASE / f"{model_key}_run{run_num}"
    raw_dir    = output_dir / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    prompt  = load_prompt()
    call_fn = CALLERS[model_key]

    total_batches = (TOTAL_ITEMS + BATCH_SIZE - 1) // BATCH_SIZE
    if batch_limit:
        total_batches = min(total_batches, batch_limit)
    print(f"\n🚀 Model: {model_id} | Run {run_num} | Total batches: {total_batches} "
          f"| temp={TEMPERATURE} | max_tokens={MAX_TOKENS}")

    n_ok, n_fail = 0, 0

    for batch_num in range(1, total_batches + 1):
        out_file = output_dir / f"batch_{batch_num:03d}.json"

        # 斷點續標：已完成的跳過
        if out_file.exists():
            print(f"  ⏭️  Batch {batch_num:03d} already done — skipping")
            continue

        # [A4] item_ids 與 image_paths 同步過濾缺圖
        all_ids  = get_batch_ids(batch_num)
        pairs    = [(i, IMAGE_DIR / f"{i}.jpg") for i in all_ids]
        missing  = [i for i, p in pairs if not p.exists()]
        if missing:
            print(f"  ⚠️  Batch {batch_num:03d}: missing images for item_ids {missing}")
        pairs = [(i, p) for i, p in pairs if p.exists()]
        if not pairs:
            print(f"  ❌ Batch {batch_num:03d}: no images found, skipping")
            continue
        item_ids    = [i for i, _ in pairs]
        image_paths = [p for _, p in pairs]

        print(f"  📸 Batch {batch_num:03d} (items {item_ids[0]}–{item_ids[-1]}, "
              f"n={len(item_ids)})... ", end="", flush=True)

        last_err, raw = None, None
        for attempt in range(MAX_RETRIES):
            try:
                raw = call_fn(image_paths, item_ids, prompt)

                # 每次回應都存 raw，成功失敗都留檔（稽核用）
                (raw_dir / f"batch_{batch_num:03d}_attempt{attempt+1}.txt"
                 ).write_text(raw, encoding="utf-8")

                items = parse_response(raw)

                # [A4+A6] 整批驗證，任何問題都重試
                problems = validate_batch(items, item_ids)
                if problems:
                    raise BatchValidationError("; ".join(problems[:5]))

                for item in items:
                    item["item_id"] = str(item["item_id"])
                    item["model"]   = model_id
                    item["run"]     = run_num

                out_file.write_text(json.dumps(items, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
                print(f"✅ ({len(items)} items)")
                n_ok += 1
                time.sleep(1)  # rate limit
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
            err_file = output_dir / f"batch_{batch_num:03d}_error.txt"
            err_file.write_text(f"{type(last_err).__name__}: {last_err}",
                                encoding="utf-8")
            print(f"  ⛔ Batch {batch_num:03d} failed after {MAX_RETRIES} attempts "
                  f"(error + raw saved)")

    print(f"\n✅ {model_key} Run {run_num} complete → {output_dir}")
    print(f"   Success: {n_ok} batches | Failed: {n_fail} batches")
    if n_fail:
        print("   ⚠️  Failed batches will be SKIPPED by majority_vote.py — "
              "re-run this script to retry them.")


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bloom's Taxonomy Direct Annotation")
    parser.add_argument("--model", required=True, choices=["gpt4o", "gemini", "claude"])
    parser.add_argument("--run",   required=True, type=int, choices=[1, 2, 3])
    parser.add_argument("--batch-limit", type=int, default=None,
                        help="only run first N batches (smoke test)")
    args = parser.parse_args()

    run_annotation(args.model, args.run, batch_limit=args.batch_limit)
