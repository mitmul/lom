#!/usr/bin/env python3
"""
Targeted high-leverage verified SFT booster for Qwen4's hardest rule-based classes
(Character, WordsLength, Processing, strict Format) using concise disjoint prompts
from ja_stackoverflow_train.jsonl.zst (ZERO test leakage!).
"""
import argparse
import asyncio
import inspect
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import httpx
from jfbench.benchmark.build import get_constraint_collections
from jfbench.prompts.ja_stackoverflow import get_all_ja_stackoverflow_prompts

def _get_openrouter_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set the OPENROUTER_API_KEY environment variable before running this script.")
    return key


TARGET_COUNTS = {
    # Character (Base Q4 got 1/14 = 7.1%!)
    "HiraganaCharacterConstraint": 20,
    "KatakanaCharacterConstraint": 20,
    "KanjiCharacterConstraint": 20,
    "RomajiCharacterConstraint": 20,
    "HalfWidthCharacterConstraint": 20,
    "FullWidthCharacterConstraint": 20,
    "JapanesePunctuationConstraint": 15,
    "NoJapanesePunctuationConstraint": 15,
    "NoCommasConstraint": 10,
    "NoWhitespaceConstraint": 10,
    # Length (Base Q4 got 2/6 = 33.3%!)
    "WordsLengthConstraint": 25,
    "CharactersLengthConstraint": 15,
    "SentencesLengthConstraint": 12,
    "NewLinesLengthConstraint": 10,
    # Strict Format (Base Q4 failed on code-fence wrappers & extra prose!)
    "JsonFormatConstraint": 15,
    "CsvFormatConstraint": 15,
    "TsvFormatConstraint": 12,
    "XmlFormatConstraint": 15,
    "YamlFormatConstraint": 12,
    "LatexTableFormatConstraint": 15,
    "MediawikiTableFormatConstraint": 15,
    "NoCodeFenceJavascriptFormatConstraint": 12,
    "NoCodeFencePythonFormatConstraint": 12,
    "CitationFormatConstraint": 12,
    "SentenceDelimiterFormatConstraint": 12,
    # Processing (under-represented hard string/sort ops!)
    "ConcatProcessingConstraint": 12,
    "DictionarySortProcessingConstraint": 12,
    "LengthSortProcessingConstraint": 12,
    "NumberSortProcessingConstraint": 12,
    "ReplacementProcessingConstraint": 15,
    "SplitProcessingConstraint": 15,
    # Notation pitfalls
    "DecimalPlacesNotationConstraint": 15,
    "GroupingNotationConstraint": 15,
    "CamelcaseNotationConstraint": 10,
    "UnitNotationConstraint": 10,
    # Rule content
    "KeywordIncludedContentConstraint": 15,
}

CLASS_HINTS = {
    "HiraganaCharacterConstraint": "ひらがな・数字・句読点・記号のみ使用可。漢字・カタカナ・英字は1文字も禁止。思考内で1文字ずつ検査すること。",
    "KatakanaCharacterConstraint": "カタカナ・数字・句読点・記号のみ使用可。ひらがな・漢字・英字・「」等の対象外記号に注意。全文字を検査すること。",
    "KanjiCharacterConstraint": "漢字・数字・記号のみ使用可。ひらがな・カタカナ・英字は1文字も禁止（助詞の「の」「は」等も使わず漢文調・熟語並列で表現）。",
    "RomajiCharacterConstraint": "ヘボン式ローマ字（ASCII英字・数字・記号・スペース）のみ使用可。日本語文字（ひらがな・カタカナ・漢字・全角記号）や英語の単語は一切禁止。",
    "HalfWidthCharacterConstraint": "すべて半角ASCII文字のみ。全角文字・日本語・全角ダッシュ（—）・全角引用符（“”）は1文字も禁止。英語または半角カナで書くこと。",
    "FullWidthCharacterConstraint": "すべて全角文字のみ。半角の #, *, -, (, ), ., :, 英数字、半角スペースは1文字も禁止（Markdown記法も使わない）。",
    "JapanesePunctuationConstraint": "コンマ(,)とピリオド(.)は数式・番号リスト(1.)・コード内を含め一切使用禁止。「、」「。」のみを使うこと。",
    "NoJapanesePunctuationConstraint": "「、」と「。」を1文字も含めずに書くこと（箇条書きや改行、半角記号などで区切る）。",
    "WordsLengthConstraint": "日本語の形態素（助詞・助動詞・句読点も含めて1語と数えられることが多い）に注意し、短く簡潔に書いて指定語数範囲の中央付近に確実に収めること。",
    "JsonFormatConstraint": "純粋なJSONテキストのみを出力。```json コードフェンスや前後の説明文は絶対に付けない。",
    "CsvFormatConstraint": "純粋なCSVのみを出力。```csv コードフェンスや説明文は一切禁止。全行の列数を厳密に一致させ、カンマを含むセルはダブルクォートで囲む。",
    "TsvFormatConstraint": "純粋なTSV（タブ区切り）のみを出力。コードフェンスや説明文禁止。全行の列数を揃える。",
    "XmlFormatConstraint": "純粋な有効XMLのみを出力。単一ルート要素を持ち、```xml コードフェンスや説明文は一切禁止。& や < は必ずエスケープする。",
    "YamlFormatConstraint": "純粋な有効YAMLのみを出力。```yaml コードフェンスや説明文禁止。",
    "LatexTableFormatConstraint": "\\begin{tabular}...\\end{tabular} ブロック1つのみをそのまま出力。```latex フェンス、\\documentclass、前後の説明文は一切禁止。",
    "MediawikiTableFormatConstraint": "{| から |} までのMediaWiki表1つのみをそのまま出力。コードフェンスや前後の文章・注釈は一切禁止。",
    "NoCodeFenceJavascriptFormatConstraint": "有効なJavaScriptコードのみをそのまま出力。``` バッククォートや日本語の説明文は一切禁止（説明は // コメントにする）。",
    "NoCodeFencePythonFormatConstraint": "有効なPythonコードのみをそのまま出力。``` バッククォートや日本語の説明文は一切禁止（説明は # コメントにする）。",
    "DecimalPlacesNotationConstraint": "回答中のすべての小数・ピリオド付き数字（箇条書きの `1.` も誤検出されるので使わない！）が必ず指定の小数点以下桁数になるようにする。",
    "GroupingNotationConstraint": "回答中のすべての4桁以上の整数（年号も含む！）を必ず指定桁区切りで表記し、区切り無しの整数を残さない。",
}

BASE_HINT = (
    "思考（reasoning）は簡潔（目安300〜600字）に要点のみ確認し、回答も簡潔にまとめてください。"
    "最終出力前に制約違反（1文字の混入、余計なコードフェンスや前置き、カウント誤差）がないか必ず1つずつ検証してください。"
)


async def call_or(client, sem, api_key, model, prompt, sys_hint, effort="low", max_tokens=2800, temp=0.5):
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": sys_hint}, {"role": "user", "content": prompt}],
        "temperature": temp,
        "max_tokens": max_tokens,
        "reasoning": {"effort": effort},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    for att in range(4):
        try:
            async with sem:
                r = await client.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
            if r.status_code == 200:
                msg = r.json()["choices"][0]["message"]
                return (msg.get("reasoning") or msg.get("reasoning_content") or "").strip(), (msg.get("content") or "").strip()
            if r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(1.5 * (2 ** att))
                continue
            return "", ""
        except Exception:
            await asyncio.sleep(1.5 * (2 ** att))
    return "", ""


async def eval_rule(c, resp: str):
    if not resp or not resp.strip():
        return False, "empty"
    ev = c.evaluate(resp)
    if asyncio.iscoroutine(ev):
        ev = await ev
    if isinstance(ev, tuple):
        return bool(ev[0]), str(ev[1] or "")
    return bool(ev), ""


async def main_async(args):
    api_key = _get_openrouter_api_key()
    rng = random.Random(args.seed)

    # Prefer concise prompts (<= 380 chars) so exact string processing / character constraints are clean & compact
    all_prompts = get_all_ja_stackoverflow_prompts()
    short_prompts = [p for p in all_prompts if 30 <= len(p.document) <= 380]
    if len(short_prompts) < 100:
        short_prompts = [p for p in all_prompts if len(p.document) <= 600]
    rng.shuffle(short_prompts)
    print(f"[Pool] Found {len(short_prompts)} concise ja_stackoverflow_train prompts (<=380 chars)", flush=True)

    cols = get_constraint_collections("train")
    fac_map = {}
    sample_doc = short_prompts[0].document
    for grp_attr in ["character", "format", "notation", "length", "rule_content", "rule_processing"]:
        for fac in getattr(cols, grp_attr):
            sig = inspect.signature(fac)
            try:
                c = fac(seed=1, document=sample_doc) if "document" in sig.parameters else fac(seed=1)
                fac_map[c.__class__.__name__] = (grp_attr, fac, "document" in sig.parameters)
            except Exception:
                pass

    tasks = []
    p_cur = 0
    for cname, cnt in TARGET_COUNTS.items():
        if cname not in fac_map:
            print(f"[Warn] {cname} not in train factory map", flush=True)
            continue
        grp_attr, fac, needs_doc = fac_map[cname]
        for _ in range(cnt):
            for _retry in range(25):
                p = short_prompts[p_cur % len(short_prompts)]
                p_cur += 1
                s = rng.randint(1, 10**9)
                try:
                    c = fac(seed=s, document=p.document) if needs_doc else fac(seed=s)
                    inst = c.instructions(train_or_test="train")
                    if not inst or not inst.strip():
                        continue
                    ptxt = p.text([c], train_or_test="train")
                    tasks.append({
                        "task_id": len(tasks),
                        "group": grp_attr,
                        "constraint_names": [cname],
                        "prompt": ptxt,
                        "constraint": c,
                    })
                    break
                except Exception:
                    continue

    rng.shuffle(tasks)
    print(f"[Pool] Built {len(tasks)} targeted hard-rule tasks across {len(TARGET_COUNTS)} classes", flush=True)

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(args.concurrency)
    stats = Counter()
    saved_by_cls = Counter()
    t0 = time.perf_counter()

    async with httpx.AsyncClient(timeout=90.0) as client:
        async def run_one(t):
            cname = t["constraint_names"][0]
            c = t["constraint"]
            ptxt = t["prompt"]
            hint1 = BASE_HINT + ("\n" + CLASS_HINTS[cname] if cname in CLASS_HINTS else "")

            # Pass 1: qwen4-35b-a3b with sharp class hint
            r1, a1 = await call_or(client, sem, api_key, "qwen/qwen4-35b-a3b", ptxt, hint1, effort="low", max_tokens=2800, temp=0.5)
            ok1, err1 = await eval_rule(c, a1)
            if ok1 and len(r1) <= 3200 and len(a1) <= 4500:
                stats["p1_35b"] += 1
                return {"task_id": t["task_id"], "group": t["group"], "constraint_names": t["constraint_names"],
                        "teacher": "qwen4-35b-a3b-boost", "prompt": ptxt, "reasoning": r1, "response": a1}

            # Pass 2: qwen4-max with exact error guidance
            hint2 = hint1 + f"\n厳密チェック注意点（必ず回避すること）: {err1[:220]}"
            r2, a2 = await call_or(client, sem, api_key, "qwen/qwen4-max", ptxt, hint2, effort="low", max_tokens=3000, temp=0.5)
            ok2, err2 = await eval_rule(c, a2)
            if ok2 and len(r2) <= 3600 and len(a2) <= 4500:
                stats["p2_max"] += 1
                return {"task_id": t["task_id"], "group": t["group"], "constraint_names": t["constraint_names"],
                        "teacher": "qwen4-max-boost", "prompt": ptxt, "reasoning": r2, "response": a2}

            # Pass 3: qwen4-max medium effort
            hint3 = hint1 + f"\n最終確認ポイント: {err2[:220]}"
            r3, a3 = await call_or(client, sem, api_key, "qwen/qwen4-max", ptxt, hint3, effort="medium", max_tokens=3600, temp=0.4)
            ok3, err3 = await eval_rule(c, a3)
            if ok3 and len(r3) <= 4200 and len(a3) <= 4500:
                stats["p3_max_med"] += 1
                return {"task_id": t["task_id"], "group": t["group"], "constraint_names": t["constraint_names"],
                        "teacher": "qwen4-max-med-boost", "prompt": ptxt, "reasoning": r3, "response": a3}

            stats["fail"] += 1
            return None

        futs = [asyncio.create_task(run_one(t)) for t in tasks]
        done = 0
        total_saved = 0
        with out_path.open("w", encoding="utf-8") as fout:
            for fut in asyncio.as_completed(futs):
                res = await fut
                done += 1
                if res is not None:
                    total_saved += 1
                    saved_by_cls[res["constraint_names"][0]] += 1
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fout.flush()
                if done % 50 == 0 or done == len(tasks):
                    print(
                        f"[Boost] {done}/{len(tasks)} ({time.perf_counter()-t0:.1f}s) | "
                        f"p1_35b={stats['p1_35b']} p2_max={stats['p2_max']} p3_med={stats['p3_max_med']} "
                        f"fail={stats['fail']} | saved={total_saved}",
                        flush=True,
                    )
    print("[Boost] Saved per class:", dict(saved_by_cls.most_common()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-jsonl", default="./jfbench_sft_data/jfbench_hard_boost.jsonl")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()
    asyncio.run(main_async(args))
