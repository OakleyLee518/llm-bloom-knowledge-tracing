"""
annotation_pipeline/annotate_reflect.py
============================================
反思標註腳本：在直接標註完成後執行

使用方式：
    python annotate_reflect.py --model gpt4o --run 1

前提：對應的 direct 標註必須已完成

v3 修正重點（2026-07-02 code review）：
  [A4] item_id 圖文交錯注入 + 逐一核對，缺圖同步過濾。
  [A5] 反思輸出欄位多、極易截斷：BATCH_SIZE 降為 5、max_tokens 8192。
  [A6] 新增完整驗證：final_bloom_level 範圍、reflection 欄位齊全、
       image_description_recheck 長度、maintain ⇒ final==previous 一致性。
  [B3] temperature 統一 0.3。
  [新] raw response 全部存檔。
  [新] 反思 context 依 item_id 對應 direct 結果，不再靠位置。
"""

import os
import json
import time
import base64
import argparse
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

IMAGE_DIR       = Path("../data/data/images")
DIRECT_BASE     = Path("../annotation_results/direct")
REFLECTIVE_BASE = Path("../annotation_results/reflective")
PROMPT_FILE     = Path("../../02_程式碼與工具/Bloom_Prompts/REFLECT_PROMPT.md")

# [A5] 反思輸出每項約 500–800 tokens，10 項必截斷 → 降為 5
BATCH_SIZE   = 5
DIRECT_BATCH = 10          # direct 階段的 batch 大小（讀檔用）
TOTAL_ITEMS  = 948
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


class BatchValidationError(Exception):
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


def load_direct_lookup(direct_dir: Path) -> dict[int, dict]:
    """讀入該 model/run 全部 direct 結果，建 {item_id: item} 查表（依 ID 對應，非位置）"""
    lookup = {}
    total_direct_batches = (TOTAL_ITEMS + DIRECT_BATCH - 1) // DIRECT_BATCH
    for b in range(1, total_direct_batches + 1):
        f = direct_dir / f"batch_{b:03d}.json"
        if not f.exists():
            continue
        for item in json.loads(f.read_text(encoding="utf-8")):
            try:
                lookup[int(str(item["item_id"]))] = item
            except (KeyError, ValueError):
                pass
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


REQUIRED_REFLECTION_FIELDS = [
    "main_cues", "decisive_factor", "alternative_levels_considered",
    "alternative_levels_detail", "judgment_basis",
    "judgment_basis_explanation", "confidence_score", "reannotation_decision",
]


def validate_batch(items: list[dict], expected: list[dict]) -> list[str]:
    """
    expected: 對應順序的 direct items（含 item_id 與 bloom_level）
    """
    problems = []
    if len(items) != len(expected):
        problems.append(f"count mismatch: got {len(items)}, expected {len(expected)}")
        return problems

    for i, (item, exp) in enumerate(zip(items, expected)):
        exp_id   = int(str(exp["item_id"]))
        exp_prev = int(exp["bloom_level"])
        prefix   = f"pos {i} (expect item_id={exp_id})"

        # ID 對齊
        try:
            got_id = int(str(item.get("item_id", "?")).strip())
        except ValueError:
            problems.append(f"{prefix}: non-integer item_id {item.get('item_id')!r}")
            continue
        if got_id != exp_id:
            problems.append(f"{prefix}: model echoed item_id={got_id} → misalignment")
            continue

        # final level 合法性
        try:
            final = int(item.get("final_bloom_level"))
        except (ValueError, TypeError):
            problems.append(f"{prefix}: final_bloom_level not int: "
                            f"{item.get('final_bloom_level')!r}")
            continue
        if not 1 <= final <= 6:
            problems.append(f"{prefix}: final_bloom_level {final} out of range")
            continue
        item["final_bloom_level"] = final

        # label 與 level 一致（以 level 為準修正）
        if item.get("final_bloom_label") != BLOOM_LABELS[final]:
            item["final_bloom_label_original"] = item.get("final_bloom_label")
            item["final_bloom_label"] = BLOOM_LABELS[final]

        # reflection 欄位齊全
        refl = item.get("reflection", {})
        missing = [k for k in REQUIRED_REFLECTION_FIELDS if k not in refl]
        if missing:
            problems.append(f"{prefix}: reflection missing {missing}")
            continue

        # maintain ⇒ final == previous 一致性
        decision = str(refl.get("reannotation_decision", "")).lower().strip()
        if decision == "maintain" and final != exp_prev:
            problems.append(f"{prefix}: decision=maintain but final={final} "
                            f"!= previous={exp_prev}")
            continue
        if decision == "change" and final == exp_prev:
            # 不算致命，修正 decision 並記錄
            refl["reannotation_decision_original"] = "change"
            refl["reannotation_decision"] = "maintain"

        # 讀圖驗證
        if len(str(item.get("image_description_recheck", ""))) < 20:
            problems.append(f"{prefix}: image_description_recheck too short "
                            f"(possible non-image reading)")

    return problems


# ===========================================================================
# API 呼叫（A4：圖文交錯注入 item_id）
# ===========================================================================

INSTRUCTION = (
    "Each image below is preceded by a text marker 'item_id=N'. "
    "Re-examine each image, reflect using the six questions in the system "
    "instructions, and output the JSON array. Each object's \"item_id\" MUST "
    "match the marker of the corresponding image. Output ONLY the JSON array."
)


def call_gpt4o(image_paths, item_ids, prompt, context) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    content = [{"type": "text", "text": context + "\n\n" + INSTRUCTION}]
    for img_path, iid in zip(image_paths, item_ids):
        content.append({"type": "text", "text": f"item_id={iid}"})
        b64 = load_image_b64(img_path)
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}",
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


def call_gemini(image_paths, item_ids, prompt, context) -> str:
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
    for img_path, iid in zip(image_paths, item_ids):
        parts.append(f"item_id={iid}")
        parts.append(Image.open(img_path))

    response = model.generate_content(parts)
    return response.text


def call_claude(image_paths, item_ids, prompt, context) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    content = [{"type": "text", "text": context + "\n\n" + INSTRUCTION}]
    for img_path, iid in zip(image_paths, item_ids):
        content.append({"type": "text", "text": f"item_id={iid}"})
        b64 = load_image_b64(img_path)
        content.append({"type": "image",
                        "source": {"type": "base64",
                                   "media_type": "image/jpeg", "data": b64}})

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

def run_reflective_annotation(model_key: str, run_num: int,
                              batch_limit: int | None = None):
    model_id   = MODEL_IDS[model_key]
    direct_dir = DIRECT_BASE / f"{model_key}_run{run_num}"
    output_dir = REFLECTIVE_BASE / f"{model_key}_run{run_num}"
    raw_dir    = output_dir / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not direct_dir.exists():
        raise FileNotFoundError(f"Direct annotation not found: {direct_dir}\n"
                                f"Run annotate_direct.py first.")

    direct_lookup = load_direct_lookup(direct_dir)
    print(f"  Direct lookup loaded: {len(direct_lookup)} items")
    if len(direct_lookup) < TOTAL_ITEMS:
        print(f"  ⚠️  Direct annotation incomplete "
              f"({TOTAL_ITEMS - len(direct_lookup)} items missing) — "
              f"those items will be skipped in reflection.")

    prompt  = load_prompt()
    call_fn = CALLERS[model_key]

    total_batches = (TOTAL_ITEMS + BATCH_SIZE - 1) // BATCH_SIZE
    if batch_limit:
        total_batches = min(total_batches, batch_limit)
    print(f"\n🔄 Reflective: {model_id} | Run {run_num} | {total_batches} batches "
          f"| batch_size={BATCH_SIZE} | temp={TEMPERATURE} | max_tokens={MAX_TOKENS}")

    n_ok, n_fail = 0, 0

    for batch_num in range(1, total_batches + 1):
        out_file = output_dir / f"batch_{batch_num:03d}.json"
        if out_file.exists():
            print(f"  ⏭️  Batch {batch_num:03d} already done")
            continue

        # [A4] 同步過濾：圖片存在 且 direct 結果存在，ids/paths/direct 三方對齊
        all_ids = get_batch_ids(batch_num)
        rows = []
        for iid in all_ids:
            img = IMAGE_DIR / f"{iid}.jpg"
            if not img.exists():
                print(f"  ⚠️  item {iid}: image missing, skipped")
                continue
            if iid not in direct_lookup:
                print(f"  ⚠️  item {iid}: no direct annotation, skipped")
                continue
            rows.append((iid, img, direct_lookup[iid]))

        if not rows:
            print(f"  ❌ Batch {batch_num:03d}: nothing to reflect, skipping")
            continue

        item_ids     = [r[0] for r in rows]
        image_paths  = [r[1] for r in rows]
        direct_items = [r[2] for r in rows]
        context      = build_reflection_context(direct_items)

        print(f"  🔍 Batch {batch_num:03d} (items {item_ids[0]}–{item_ids[-1]}, "
              f"n={len(item_ids)})... ", end="", flush=True)

        last_err, raw = None, None
        for attempt in range(MAX_RETRIES):
            try:
                raw = call_fn(image_paths, item_ids, prompt, context)
                (raw_dir / f"batch_{batch_num:03d}_attempt{attempt+1}.txt"
                 ).write_text(raw, encoding="utf-8")

                items = parse_response(raw)

                problems = validate_batch(items, direct_items)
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
            print(f"  ⛔ Batch {batch_num:03d} failed after {MAX_RETRIES} attempts")

    print(f"\n✅ Reflective {model_key} Run {run_num} → {output_dir}")
    print(f"   Success: {n_ok} batches | Failed: {n_fail} batches")
    if n_fail:
        print("   ⚠️  Re-run this script to retry failed batches.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bloom's Taxonomy Reflective Annotation")
    parser.add_argument("--model", required=True, choices=["gpt4o", "gemini", "claude"])
    parser.add_argument("--run",   required=True, type=int, choices=[1, 2, 3])
    parser.add_argument("--batch-limit", type=int, default=None,
                        help="only run first N batches (smoke test)")
    args = parser.parse_args()

    run_reflective_annotation(args.model, args.run, batch_limit=args.batch_limit)
