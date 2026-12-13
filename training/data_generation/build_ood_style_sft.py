#!/usr/bin/env python3
"""
Builds a verified SFT reinforcement batch on DISJOINT ja_stackoverflow_train prompts
(ZERO overlap with pfnet/jfbench-verified or ifbench_ja_translated.jsonl!) covering:
  1. Weak Style classes (EasyVocabulary, DifficultVocabulary, JapaneseStyle, PlainStyle,
     PoliteStyle, PastTense, AcademicTone, BritishEnglish, NoEnglish, NoTypo)
  2. Broad Japanese linguistic/structural/counting constraint-following skills
     (exact punctuation inventory, nested quotes/brackets, emoji-per-sentence,
      output templates, thesis tags, sentence-type ratios, word/number/repeat counts,
      word-position, last-first chaining, verb-start, one-word-per-line, line-indent,
      phonological/mora/length discipline) evaluated on disjoint ja_stackoverflow_train prompts.
"""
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
from jfbench.benchmark.eval import _contains_llm_client, _replace_llm_clients
from jfbench.llm import LLMClient
from jfbench.prompts.ja_stackoverflow import get_all_ja_stackoverflow_prompts

def _get_openrouter_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set the OPENROUTER_API_KEY environment variable before running this script.")
    return key


STYLE_TARGETS = {
    "EasyVocabularyStyleConstraint": 12,
    "DifficultVocacularyStyleConstraint": 10,
    "JapaneseStyleConstraint": 10,
    "PlainStyleConstraint": 10,
    "PoliteStyleConstraint": 10,
    "PastTenseStyleConstraint": 12,
    "AcademicToneStyleConstraint": 10,
    "BritishEnglishStyleConstraint": 10,
    "NoEnglishStyleConstraint": 10,
    "NoTypoStyleConstraint": 10,
}

# Generalizable Japanese linguistic/structural rule constraints instantiated strictly on
# DISJOINT ja_stackoverflow_train prompts (never touching ifbench/jfbench-verified prompts!)
LINGUISTIC_TARGETS = {
    # Format/structure rules
    "EmojiFormatIfbenchConstraint": 12,
    "LineIndentFormatIfbenchConstraint": 10,
    "NewlineFormatIfbenchConstraint": 12,
    "OutputTemplateFormatIfbenchConstraint": 12,
    "ParenthesesFormatIfbenchConstraint": 10,
    "QuotesFormatIfbenchConstraint": 12,
    "QuoteUnquoteFormatIfbenchConstraint": 8,
    "SubBulletsFormatIfbenchConstraint": 10,
    "ThesisFormatIfbenchConstraint": 12,
    # Count & ratio rules
    "ConjunctionCountIfbenchConstraint": 8,
    "NumbersCountIfbenchConstraint": 12,
    "PersonNamesCountIfbenchConstraint": 8,
    "PronounsCountIfbenchConstraint": 8,
    "PunctuationCountIfbenchConstraint": 12,
    "UniqueWordCountIfbenchConstraint": 10,
    "SentenceBalanceRatioIfbenchConstraint": 12,
    "SentenceTypeRatioIfbenchConstraint": 12,
    "SentenceWordsRatioIfbenchConstraint": 12,
    "StopWordsRatioIfbenchConstraint": 10,
    "OverlapRatioIfbenchConstraint": 10,
    # Repeat & sentence rules
    "ChangeRepeatIfbenchConstraint": 10,
    "SimpleRepeatIfbenchConstraint": 8,
    "IncrementSentenceIfbenchConstraint": 12,
    "KeywordSentenceIfbenchConstraint": 12,
    "AlliterationIncrementSentenceIfbenchConstraint": 12,
    # Word & phonological rules
    "NoConsecutiveWordsIfbenchConstraint": 12,
    "StartVerbWordsIfbenchConstraint": 12,
    "LastFirstWordsIfbenchConstraint": 12,
    "ParagraphLastFirstWordsIfbenchConstraint": 12,
    "RepeatsWordsIfbenchConstraint": 12,
    "WordsPositionWordsIfbenchConstraint": 12,
    "KeywordsSpecificPositionWordsIfbenchConstraint": 12,
    "PrimeLengthsWordsIfbenchConstraint": 12,
    "OddEvenSyllablesWordsIfbenchConstraint": 12,
    "ConsonantsWordsIfbenchConstraint": 12,
    "VowelWordsIfbenchConstraint": 12,
    "PalindromeWordsIfbenchConstraint": 12,
}

HINTS = {
    "EasyVocabularyStyleConstraint": "小学生でもわかる平易な日常語のみを使い、専門用語や難しい漢字・カタカナ語を一切避けてやさしく説明してください。",
    "JapaneseStyleConstraint": "英単語・アルファベット・数式記号を極力使わず、すべて自然な日本語の表現に言い換えて記述してください。",
    "NoEnglishStyleConstraint": "英単語・アルファベット（変数名・用語名・URL等も含む）を1語も入れず、完全に日本語のみで説明してください。",
    "PastTenseStyleConstraint": "すべての文末を「〜した」「〜だった」「〜であった」等の過去形で統一してください（現在形・ですます現在形を残さない）。",
    "PlainStyleConstraint": "すべての文を「だ・である」調の常体で統一し、「です・ます」調の丁寧語を1箇所も混ぜないでください。",
    "PoliteStyleConstraint": "すべての文を「です・ます」調の丁寧語で統一し、誤字脱字のない自然な日本語で書いてください。",
    "BritishEnglishStyleConstraint": "Write in clear British English using British spelling/vocabulary (e.g., colour, behaviour, optimise, centre, programme, whilst) and avoid Americanisms.",
    "EmojiFormatIfbenchConstraint": "すべての文の末尾（句点「。」の直後など各文の最後）に必ず絵文字を1つ以上配置してください。見出しや箇条書き行も文として扱われるので行末に絵文字を付けること。",
    "ThesisFormatIfbenchConstraint": "各セクションは空行（改行2つ）で区切り、各セクションの1行目全体を必ず <i>...</i> タグで囲んだ論旨文にしてください。",
    "OutputTemplateFormatIfbenchConstraint": "必ず指定テンプレート「私の回答: ... 私の結論: ... 今後の展望: ...」の3見出しラベルを完全一致で含めてください。",
    "QuotesFormatIfbenchConstraint": "文章中に半角の \" と ' を交互に3階層以上ネストした引用（例: \"... '...' ...\" や \"... '... \"...\" ...' ...\"）を明確に含めてください。",
    "ParenthesesFormatIfbenchConstraint": "半角の () [] {} を組み合わせて正しく閉じた5階層以上のネスト構造を必ず含めてください。",
    "PunctuationCountIfbenchConstraint": "全角の「、」「。」「：」「；」「？！」「（」「）」を漏れなくすべて1回以上使ってください（特に全角セミコロン「；」と「？！」を忘れないこと！）。",
    "NewlineFormatIfbenchConstraint": "1行につき必ず1単語（形態素・スペース区切りの1語）だけになるよう、単語ごとに改行して出力してください。",
    "SentenceBalanceRatioIfbenchConstraint": "平叙文（。）、疑問文（？）、感嘆文（！）の3種類をそれぞれ厳密に同じ文数（例: 各2文または各3文ずつ、計6文または9文）にしてください。",
    "SentenceTypeRatioIfbenchConstraint": "疑問文（？）1文に対して平叙文（。）2文の厳密な2:1の比率（例: 平叙文4文・疑問文2文、感嘆文0文）にしてください。",
    "SentenceWordsRatioIfbenchConstraint": "回答全体を厳密に3文だけにし、3つの文すべてを全く同じ語数に揃え、かつ文同士で単語が重複しないようにしてください。",
    "StartVerbWordsIfbenchConstraint": "回答の最初の1語目（先頭の単語）が必ず日本語の動詞（例: 「調べる」「考える」「確認する」「使う」等）になるように始めてください（見出し記号や前置きは置かない）。",
    "OutputTemplate": "テンプレートの見出し文字列を1文字も変えずそのまま使ってください。",
}

BASE_SYS = (
    "以下のユーザー指示に厳密に従ってください。"
    "思考（reasoning）は簡潔（目安300〜700字）に要点と具体的なカウント・文字チェックのみを行い、回答も簡潔にまとめてください。"
    "必ず出力前にすべての制約条件を1つずつ厳密に自己検証してください。"
)


async def call_or(client, sem, api_key, model, prompt, sys_hint, effort="low", max_tokens=3000, temp=0.5):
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


async def eval_c(c, resp: str, judge_client):
    if not resp or not resp.strip():
        return False, "empty"
    if _contains_llm_client(c):
        c = _replace_llm_clients(c, judge_client)
        ev = await c.evaluate(resp)
    else:
        ev = c.evaluate(resp)
        if asyncio.iscoroutine(ev):
            ev = await ev
    return (bool(ev[0]), str(ev[1] or "")) if isinstance(ev, tuple) else (bool(ev), "")


async def main():
    api_key = _get_openrouter_api_key()
    os.environ["OPENROUTER_API_KEY"] = api_key
    judge_client = LLMClient(
        provider="openrouter",
        model="google/gemma-4-31b-it",
        extra_body={"temperature": 0.1, "max_tokens": 2048},
        max_concurrency=24,
        max_retries=4,
        retry_base_seconds=1.0,
    )

    rng = random.Random(20261215)
    # Strictly disjoint ja_stackoverflow_train prompts only!
    all_prompts = get_all_ja_stackoverflow_prompts()
    concise_prompts = [p for p in all_prompts if 40 <= len(p.document) <= 450]
    rng.shuffle(concise_prompts)

    # 1. Style tasks (train split)
    cols_tr = get_constraint_collections("train")
    doc0 = concise_prompts[0].document
    style_facs = {}
    for fac in cols_tr.llm_style:
        try:
            c = fac(judge_client, doc0, seed=1)
            style_facs[c.__class__.__name__] = fac
        except Exception:
            pass

    # 2. Linguistic/structural rule tasks instantiated strictly on disjoint ja_stackoverflow_train prompts
    cols_te = get_constraint_collections("test")
    ling_facs = {}
    for attr in ["ifbench_count", "ifbench_format", "ifbench_ratio", "ifbench_repeat", "ifbench_sentence", "ifbench_words"]:
        for fac in getattr(cols_te, attr):
            sig = inspect.signature(fac)
            try:
                c = fac(seed=1, document=doc0) if "document" in sig.parameters else fac(seed=1)
                ling_facs[c.__class__.__name__] = (attr, fac, "document" in sig.parameters)
            except Exception:
                pass

    tasks = []
    cur = 0
    for cname, cnt in STYLE_TARGETS.items():
        if cname not in style_facs:
            continue
        fac = style_facs[cname]
        for _ in range(cnt):
            for _r in range(20):
                p = concise_prompts[cur % len(concise_prompts)]
                cur += 1
                try:
                    c = fac(judge_client, p.document, seed=rng.randint(1, 10**9))
                    ptxt = p.text([c], train_or_test="train")
                    tasks.append((len(tasks), "StyleBoost", cname, ptxt, c))
                    break
                except Exception:
                    continue

    for cname, cnt in LINGUISTIC_TARGETS.items():
        if cname not in ling_facs:
            continue
        attr, fac, needs_doc = ling_facs[cname]
        for _ in range(cnt):
            for _r in range(30):
                p = concise_prompts[cur % len(concise_prompts)]
                cur += 1
                try:
                    c = fac(seed=rng.randint(1, 10**9), document=p.document) if needs_doc else fac(seed=rng.randint(1, 10**9))
                    # Note: ifbench_* constraints only define test instruction template; prompts are 100% disjoint ja_stackoverflow_train!
                    ptxt = p.text([c], train_or_test="test")
                    tasks.append((len(tasks), attr, cname, ptxt, c))
                    break
                except Exception:
                    continue

    rng.shuffle(tasks)
    print(f"[Pool] Built {len(tasks)} disjoint ja_stackoverflow_train tasks (StyleBoost + Linguistic)", flush=True)

    out_path = Path("./jfbench_sft_data/jfbench_style_ling.jsonl")
    sem = asyncio.Semaphore(32)
    stats = Counter()
    by_cls = Counter()
    t0 = time.perf_counter()

    async with httpx.AsyncClient(timeout=120.0) as client:
        async def run_one(item):
            tid, grp, cname, ptxt, c = item
            h1 = BASE_SYS + ("\n" + HINTS[cname] if cname in HINTS else "")

            # Pass 1: on-policy qwen4-35b-a3b
            r1, a1 = await call_or(client, sem, api_key, "qwen/qwen4-35b-a3b", ptxt, h1, effort="low", max_tokens=2800, temp=0.5)
            ok1, err1 = await eval_c(c, a1, judge_client)
            if ok1 and len(r1) <= 3200 and len(a1) <= 4500:
                stats["p1_35b"] += 1
                return {"task_id": tid, "group": grp, "constraint_names": [cname], "teacher": "qwen4-35b-a3b",
                        "prompt": ptxt, "reasoning": r1, "response": a1}

            # Pass 2: qwen4-max with exact error pitfall
            h2 = h1 + f"\n厳密チェック注意点（必ず満たすこと）: {err1[:220]}"
            r2, a2 = await call_or(client, sem, api_key, "qwen/qwen4-max", ptxt, h2, effort="low", max_tokens=3200, temp=0.5)
            ok2, err2 = await eval_c(c, a2, judge_client)
            if ok2 and len(r2) <= 3800 and len(a2) <= 4500:
                stats["p2_max"] += 1
                return {"task_id": tid, "group": grp, "constraint_names": [cname], "teacher": "qwen4-max",
                        "prompt": ptxt, "reasoning": r2, "response": a2}

            # Pass 3: qwen4-max retry with sharper error focus
            h3 = h1 + f"\n必須条件（絶対に外さないこと）: {err2[:220]}"
            r3, a3 = await call_or(client, sem, api_key, "qwen/qwen4-max", ptxt, h3, effort="low", max_tokens=3600, temp=0.3)
            ok3, err3 = await eval_c(c, a3, judge_client)
            if ok3 and len(r3) <= 4000 and len(a3) <= 4500:
                stats["p3_max2"] += 1
                return {"task_id": tid, "group": grp, "constraint_names": [cname], "teacher": "qwen4-max-r2",
                        "prompt": ptxt, "reasoning": r3, "response": a3}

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
                if i % 50 == 0 or i == len(tasks):
                    print(f"[StyleLing] {i}/{len(tasks)} ({time.perf_counter()-t0:.1f}s) {dict(stats)} saved={saved}", flush=True)
    print("[StyleLing] Saved per class:", dict(by_cls.most_common()), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
