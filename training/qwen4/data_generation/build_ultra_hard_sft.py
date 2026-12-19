import os
#!/usr/bin/env python3
"""
Sweep the 11 hardest rule-based classes (Hiragana, Katakana, Kanji, Romaji, FullWidth,
KeywordIncluded, Replacement, Split, DictionarySort, NumberSort, Concat) using concise
disjoint ja_stackoverflow_train prompts and qwen/qwen4-max (effort=low -> high).
"""
import asyncio
import inspect
import json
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


TARGETS = {
    "HiraganaCharacterConstraint": 18,
    "KatakanaCharacterConstraint": 18,
    "KanjiCharacterConstraint": 18,
    "RomajiCharacterConstraint": 18,
    "FullWidthCharacterConstraint": 15,
    "KeywordIncludedContentConstraint": 15,
    "ReplacementProcessingConstraint": 15,
    "SplitProcessingConstraint": 15,
    "DictionarySortProcessingConstraint": 12,
    "NumberSortProcessingConstraint": 12,
    "ConcatProcessingConstraint": 12,
}

EXTRA_HINTS = {
    "HiraganaCharacterConstraint": "出力はひらがな・句読点「、」「。」・数字のみ。漢字・カタカナ・英字・括弧・マークダウン記号は1文字も使用禁止。短い文で確実にひらがなのみにすること。",
    "KatakanaCharacterConstraint": "出力はカタカナ・句読点「、」「。」・長音「ー」・中黒「・」・数字のみ。ひらがな・漢字・英字・鉤括弧「」・マークダウン記号は1文字も使用禁止。短い文で確実にカタカナのみにすること。",
    "KanjiCharacterConstraint": "出力は漢字・句読点「、」「。」・数字のみ。ひらがな・カタカナ・英字は1文字も禁止（助詞を使わず漢文・熟語体で簡潔に記述）。",
    "RomajiCharacterConstraint": "出力はヘボン式ローマ字のASCII英字・スペース・半角カンマ/ピリオドのみ。日本語文字・全角記号・英単語（英語の文章）は一切禁止。短い日本語の回答をローマ字に転写すること。",
    "FullWidthCharacterConstraint": "出力のすべての文字を全角のみにする。半角の英数字・半角スペース・半角記号(#, *, -, ., :, (, ), /, `)は1文字も混ぜない。Markdown記法は使わない。",
    "KeywordIncludedContentConstraint": "指定された各キーワードの出現回数を、思考内で下書きを1回ずつ数えながら正確に一致させること（部分一致・重複カウントにも注意）。",
    "ReplacementProcessingConstraint": "指示文のインデックス（0始まり）を思考内で1文字ずつ数え、指定範囲だけを正確に置換した文字列をそのまま含めること。",
    "SplitProcessingConstraint": "指示文の文字数を正確に数え、指定個数に等分割した要素を [ <文字列1>, <文字列2>, ... ] 形式で正確に含めること。",
    "DictionarySortProcessingConstraint": "指示文の各文をUnicode辞書順で正確にソートし、指定の [ <文1>, <文2>, ... ] 形式で含めること。",
    "NumberSortProcessingConstraint": "指示文の各文に含まれる数字の和を正確に計算し、昇順に並べて [ <文1>, <文2>, ... ] 形式で含めること。",
    "ConcatProcessingConstraint": "指示文を改行やスペースを挟まず指定回数そのまま連続結合した文字列を正確に含めること。",
}


async def call_or(client, sem, api_key, model, prompt, sys_hint, effort="low", max_tokens=3200, temp=0.4):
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
    return (bool(ev[0]), str(ev[1] or "")) if isinstance(ev, tuple) else (bool(ev), "")


async def main():
    api_key = _get_openrouter_api_key()
    rng = random.Random(20261214)
    # Very concise prompts (<= 220 chars) make exact character/processing constraints super clean!
    prompts = [p for p in get_all_ja_stackoverflow_prompts() if 25 <= len(p.document) <= 220]
    if len(prompts) < 80:
        prompts = [p for p in get_all_ja_stackoverflow_prompts() if 25 <= len(p.document) <= 320]
    rng.shuffle(prompts)

    cols = get_constraint_collections("train")
    fac_map = {}
    doc0 = prompts[0].document
    for grp_attr in ["character", "rule_content", "rule_processing"]:
        for fac in getattr(cols, grp_attr):
            sig = inspect.signature(fac)
            try:
                c = fac(seed=1, document=doc0) if "document" in sig.parameters else fac(seed=1)
                fac_map[c.__class__.__name__] = (grp_attr, fac, "document" in sig.parameters)
            except Exception:
                pass

    tasks = []
    cur = 0
    for cname, cnt in TARGETS.items():
        if cname not in fac_map:
            continue
        grp_attr, fac, needs_doc = fac_map[cname]
        for _ in range(cnt):
            for _r in range(30):
                p = prompts[cur % len(prompts)]
                cur += 1
                s = rng.randint(1, 10**9)
                try:
                    c = fac(seed=s, document=p.document) if needs_doc else fac(seed=s)
                    if not c.instructions(train_or_test="train"):
                        continue
                    tasks.append((len(tasks), grp_attr, cname, p.text([c], train_or_test="train"), c))
                    break
                except Exception:
                    continue

    out_path = Path("./jfbench_sft_data/jfbench_ultra_hard.jsonl")
    sem = asyncio.Semaphore(24)
    stats = Counter()
    by_cls = Counter()
    t0 = time.perf_counter()

    async with httpx.AsyncClient(timeout=120.0) as client:
        async def run_one(item):
            tid, grp, cname, ptxt, c = item
            h1 = "思考は簡潔（300〜700字）に要点と文字単位の検証のみを行い、回答も簡潔にまとめてください。\n" + EXTRA_HINTS[cname]
            r1, a1 = await call_or(client, sem, api_key, "qwen/qwen4-max", ptxt, h1, effort="low", max_tokens=2800, temp=0.4)
            ok1, err1 = await eval_rule(c, a1)
            if ok1 and len(r1) <= 3500 and len(a1) <= 4000:
                stats["p1_max_low"] += 1
                return {"task_id": tid, "group": grp, "constraint_names": [cname], "teacher": "qwen4-max-ultra",
                        "prompt": ptxt, "reasoning": r1, "response": a1}

            h2 = h1 + f"\n注意（厳密検証）: {err1[:200]}"
            r2, a2 = await call_or(client, sem, api_key, "qwen/qwen4-max", ptxt, h2, effort="high", max_tokens=4500, temp=0.3)
            ok2, err2 = await eval_rule(c, a2)
            if ok2 and len(r2) <= 4500 and len(a2) <= 4000:
                stats["p2_max_high"] += 1
                return {"task_id": tid, "group": grp, "constraint_names": [cname], "teacher": "qwen4-max-high",
                        "prompt": ptxt, "reasoning": r2, "response": a2}

            stats["fail"] += 1
            return None

        futs = [asyncio.create_task(run_one(it)) for it in tasks]
        saved = 0
        with out_path.open("w", encoding="utf-8") as fout:
            for i, fut in enumerate(asyncio.as_completed(futs), 1):
                res = await fut
                if res:
                    saved += 1
                    by_cls[res["constraint_names"][0]] += 1
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fout.flush()
                if i % 30 == 0 or i == len(tasks):
                    print(f"[Ultra] {i}/{len(tasks)} ({time.perf_counter()-t0:.1f}s) {dict(stats)} saved={saved}", flush=True)
    print("[Ultra] Saved per class:", dict(by_cls.most_common()), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
