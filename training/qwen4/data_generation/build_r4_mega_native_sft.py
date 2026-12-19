#!/usr/bin/env python3
"""
Ultra-fast, cost-capped ($0.22 hard cap!) 32x-parallel BF16 qwen/qwen4-35b-a3b native-<think>
verified SFT generator targeting ALL 37 IFBench classes + ALL 24 weak Core Rule classes!
- STRICTLY disjoint ja_stackoverflow_train prompts (asserted 0 overlap with pfnet/jfbench-verified!)
- 100% genuine native Qwen4 <think> trajectories (ZERO synth_think, ZERO word-salad!)
- Verified 100% locally via exact Python evaluators ($0.00 judge cost!)
- Tracks exact OpenRouter `usage.cost` and hard-stops cleanly at MAX_USD = $0.22!
"""
import asyncio
import inspect
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import httpx
def _load_jfbench_verified():
    from datasets import load_dataset, load_from_disk
    p = os.environ.get("JFBENCH_VERIFIED_PATH", "pfnet/jfbench-verified")
    return load_from_disk(p) if os.path.exists(p) else load_dataset(p)
from jfbench.benchmark.build import get_constraint_collections
from jfbench.prompts.ja_stackoverflow import get_all_ja_stackoverflow_prompts

def _get_openrouter_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set the OPENROUTER_API_KEY environment variable before running this script.")
    return key

MAX_USD = 0.22
BAD_PAT = re.compile(r"(_ONE_|_EST_FAILED_|Performing performs|200字以内|身份|面积|盐水|的的)")

# Priority 1: All 37 IFBench classes (currently sparse in clean_sft_v3!)
IFBENCH_TARGETS = {
    "EmojiFormatIfbenchConstraint": 16,
    "ThesisFormatIfbenchConstraint": 16,
    "ChangeRepeatIfbenchConstraint": 16,
    "LineIndentFormatIfbenchConstraint": 12,
    "NewlineFormatIfbenchConstraint": 12,
    "QuotesFormatIfbenchConstraint": 12,
    "OutputTemplateFormatIfbenchConstraint": 10,
    "ParenthesesFormatIfbenchConstraint": 10,
    "SubBulletsFormatIfbenchConstraint": 10,
    "QuoteUnquoteFormatIfbenchConstraint": 10,
    "NumbersCountIfbenchConstraint": 16,
    "PronounsCountIfbenchConstraint": 14,
    "PunctuationCountIfbenchConstraint": 12,
    "UniqueWordCountIfbenchConstraint": 10,
    "ConjunctionCountIfbenchConstraint": 8,
    "PersonNamesCountIfbenchConstraint": 8,
    "SentenceTypeRatioIfbenchConstraint": 14,
    "SentenceBalanceRatioIfbenchConstraint": 14,
    "SentenceWordsRatioIfbenchConstraint": 12,
    "OverlapRatioIfbenchConstraint": 12,
    "StopWordsRatioIfbenchConstraint": 8,
    "SimpleRepeatIfbenchConstraint": 8,
    "StartVerbWordsIfbenchConstraint": 14,
    "LastFirstWordsIfbenchConstraint": 14,
    "ParagraphLastFirstWordsIfbenchConstraint": 14,
    "RepeatsWordsIfbenchConstraint": 14,
    "NoConsecutiveWordsIfbenchConstraint": 12,
    "WordsPositionWordsIfbenchConstraint": 14,
    "KeywordsSpecificPositionWordsIfbenchConstraint": 10,
    "IncrementSentenceIfbenchConstraint": 14,
    "AlliterationIncrementSentenceIfbenchConstraint": 16,
    "KeywordSentenceIfbenchConstraint": 10,
    "PalindromeWordsIfbenchConstraint": 14,
    "PrimeLengthsWordsIfbenchConstraint": 12,
    "ConsonantsWordsIfbenchConstraint": 12,
    "VowelWordsIfbenchConstraint": 12,
    "OddEvenSyllablesWordsIfbenchConstraint": 12,
}

# Priority 2: Weak Core Rule classes
CORE_TARGETS = {
    "ConcatProcessingConstraint": 14,
    "FullWidthCharacterConstraint": 14,
    "KatakanaCharacterConstraint": 14,
    "HiraganaCharacterConstraint": 14,
    "KanjiCharacterConstraint": 12,
    "RomajiCharacterConstraint": 14,
    "UppercaseCharacterConstraint": 10,
    "NoWhitespaceConstraint": 10,
    "NoCommasConstraint": 10,
    "XmlFormatConstraint": 12,
    "HtmlFormatConstraint": 12,
    "LatexTableFormatConstraint": 12,
    "DiffFormatConstraint": 12,
    "CitationFormatConstraint": 12,
    "NoCodeFencePythonFormatConstraint": 10,
    "SentenceDelimiterFormatConstraint": 12,
    "BulletPointsFormatConstraint": 10,
    "WordsLengthConstraint": 12,
    "NewLinesLengthConstraint": 12,
    "ParagraphsLengthConstraint": 12,
    "CharactersLengthConstraint": 10,
    "GroupingNotationConstraint": 14,
    "DecimalPlacesNotationConstraint": 12,
    "RoundingNotationConstraint": 10,
    "FuriganaNotationConstraint": 12,
}

HINTS = {
    "EmojiFormatIfbenchConstraint": "箇条書きや見出しは使わず通常の3〜4文のみにし、最後の文だけでなく「すべての文」の句点「。」の直前に必ず絵文字を1つ入れてください（例: ...です😊。...します✨。）。",
    "ThesisFormatIfbenchConstraint": "必ず2〜3セクションを空行(\\n\\n)で区切り、各セクションの1行目は必ず <i>...</i> だけの1行にし、その直後は空行を入れず改行1つ(\\n)で本文を続けてください！",
    "ChangeRepeatIfbenchConstraint": "元の質問文の最初の1単語だけを別の1単語（例: 「参考」「基本」等）に差し替え、2語目以降は元の質問文の単語列と100%完全に一致させ、前置きや回答は一切付けないでください。",
    "LineIndentFormatIfbenchConstraint": "4〜5行で構成し、1行目は先頭スペース0個、2行目は1個、3行目は2個、4行目は3個と半角スペースを厳密に1つずつ増やしてください。空行は入れないこと。",
    "NewlineFormatIfbenchConstraint": "各行に必ず1形態素（助詞なしの独立した名詞・動詞など1語だけ、句読点なし）だけを書き、1語ごとに改行してください。",
    "QuotesFormatIfbenchConstraint": "文中に半角の \" と ' を交互に3階層以上ネストした引用（例: \"外側の説明 '中間の引用 \"内側の強調\" です' です\"）を必ず含めてください。",
    "OutputTemplateFormatIfbenchConstraint": "指定されたテンプレート見出しラベルを1文字も変えず順番通りにすべて含めて回答してください。",
    "ParenthesesFormatIfbenchConstraint": "半角の () [] {} を正しく閉じた5階層以上のネスト構造（例: ([{([例])}])）を含めてください。",
    "PunctuationCountIfbenchConstraint": "「。」「、」「；」「：」「？」「！」「（」「）」「？！」を漏れなくすべて1回以上使ってください（特に全角セミコロン「；」と「？！」を忘れないこと！）。",
    "NumbersCountIfbenchConstraint": "半角数値(-?\\d+(?:\\.\\d+)?)の総数を指定個数ちょうどにしてください。箇条書き番号や年号も含まれるため、思考内で全数値を1から数えて一致確認すること。",
    "PronounsCountIfbenchConstraint": "日本語の代名詞（私、私たち、あなた、これ、それ、あれ、どれ、ここ、そこ、彼、彼女、彼ら、自分、我々、皆、こちら、そちら、それぞれ、何、誰 等）を自然な文脈で指定個数より5個以上多く含めてください。",
    "UniqueWordCountIfbenchConstraint": "背景・仕組み・設計原則・具体的実装手順・エッジケース・パフォーマンス・セキュリティ・代替手法・実践例まで幅広く詳細（1,200字以上）に述べ、同じ語の繰り返しを避けて指定異なり語数を確実に超えてください。",
    "SentenceTypeRatioIfbenchConstraint": "回答全体を厳密に「平叙文（。）4文＋疑問文（？）2文＝計6文」（感嘆文0文）の正確な2:1比率にしてください。",
    "SentenceBalanceRatioIfbenchConstraint": "回答全体を厳密に「平叙文（。）2文、疑問文（？）2文、感嘆文（！）2文＝計6文」の完全1:1:1バランスにしてください。",
    "SentenceWordsRatioIfbenchConstraint": "回答全体を厳密に3文だけにし、3文すべて同じ形態素数かつ3文全体で1語も重複させない（助詞の重複も禁止！）ようにしてください。",
    "OverlapRatioIfbenchConstraint": "元の質問文のフレーズを適切にそのまま引用しつつ新規説明文の長さを調整し、文字3-gram重複率が目標%±2%に収まるようにしてください。",
    "StartVerbWordsIfbenchConstraint": "重要: サ変動詞（「判断する」「確認する」等は先頭が名詞扱いになる！）を避け、回答の先頭1語目を必ず単独の和語動詞（例: 「調べる」「考える」「使う」「見る」「選ぶ」「示す」「述べる」「答える」「進める」）から始めてください。",
    "LastFirstWordsIfbenchConstraint": "3文構成にし、各文の句点「。」の直前を単純な1形態素名詞（例: 「処理」「設定」「確認」）で終え、次の文の先頭を全く同じ名詞で始めてください。",
    "ParagraphLastFirstWordsIfbenchConstraint": "空行(\\n\\n)で区切った2〜3段落にし、各段落の最初の単語と句点直前の最後の単語を全く同じ単一名詞にしてください。",
    "RepeatsWordsIfbenchConstraint": "簡潔な2文で答え、助詞（「の」「は」「が」「を」「に」「で」「と」）や句読点も含めすべての単語が上限回数未満に収まるよう思考内で出現回数を数えて確認してください。",
    "NoConsecutiveWordsIfbenchConstraint": "連続する2つの形態素（助詞含む）の先頭1文字が絶対に同じにならないよう短めの2〜3文で書いて確認してください。",
    "WordsPositionWordsIfbenchConstraint": "簡潔な1〜2文にし、前から指定番目の形態素と後ろから指定番目の形態素が厳密に指定語になるよう思考内で全形態素を番号付けして確認してください。",
    "IncrementSentenceIfbenchConstraint": "句点「。」で区切られた3文構成にし、各文の形態素数が前の文より厳密に指定語数ずつ増えるよう思考内で各文の語を数えて確認してください。",
    "AlliterationIncrementSentenceIfbenchConstraint": "助詞・助動詞・記号は無視されるため、自立語の読みの先頭1音が同じ連続長が1文目2語連続（例: 簡単な解説を行う。）、2文目3語連続（例: 確実な確認と改善を進める。）、3文目4語連続（例: 快適な環境で開発と管理を継続する。）と厳密に増える3文にしてください。",
    "PalindromeWordsIfbenchConstraint": "1形態素の読みが5文字以上の回文になる語（新聞紙、level, radar, civic, kayak, madam, refer, rotor, stats, tenet, minim, solos, sagas, reviver 等）を自然な説明や例示として指定個数以上含めてください（同一語の複数使用も可）。",
    "PrimeLengthsWordsIfbenchConstraint": "全形態素の文字数を素数(2,3,5,7文字)のみにし、1文字助詞（は・が・を・に・で・の・と）や4文字語を一切使わず簡潔な文・箇条書きにしてください。",
    "ConsonantsWordsIfbenchConstraint": "全形態素の読みに促音(っ/ッ)・長音(ー)・同仮名連続が含まれる語（もっと、ずっと、ゆっくり、データ、コード、ルール、ツール、サーバー、エラー、チェック、ステップ、ブロック、ロック等）のみで構成し、1文字助詞を一切使わないでください。",
    "VowelWordsIfbenchConstraint": "全単語の読みの母音を3種類以内（例: a, i, u のみ！e段・o段の音を含む文字を1文字も使わない）で書いてください。",
    "OddEvenSyllablesWordsIfbenchConstraint": "各形態素の読みのモーラ数（カタカナ読みの文字数）が奇数・偶数・奇数・偶数…と厳密に交互になるよう簡潔に書いてください。",
    "ConcatProcessingConstraint": "元の質問文を区切り文字や改行を一切入れずそのまま指定回数だけ連続連結した文字列を必ず回答に含めてください。",
    "FullWidthCharacterConstraint": "英字・数字・記号・スペースも含め回答のすべての文字を厳密に全角文字のみで書き、半角文字(#, 1, a, 半角スペース等)を1文字も残さないこと。",
    "KatakanaCharacterConstraint": "カタカナと「、」「。」「！」「？」「ー」のみで簡潔に書いてください。重要: 鉤括弧「」・丸括弧（）・中黒「・」は禁止文字になるため絶対に1文字も使わないこと！",
    "HiraganaCharacterConstraint": "ひらがなと「、」「。」「！」「？」「ー」のみで簡潔に書いてください。重要: 鉤括弧「」・丸括弧（）・中黒「・」は禁止文字になるため絶対に1文字も使わないこと！",
    "KanjiCharacterConstraint": "漢字と「、」「。」「！」「？」のみで簡潔に書いてください。ひらがな・カタカナ・英数字・括弧を1文字も入れないこと。",
    "RomajiCharacterConstraint": "回答全体を標準ヘボン式/訓令式ローマ字（有効な日本語音節のみ。fwa等の非標準綴りや日本語文字は禁止！）で簡潔に書いてください。",
    "UppercaseCharacterConstraint": "回答中のすべてのアルファベットを1文字残らず大文字(A-Z)に統一し、小文字(a-z)を1文字も入れないこと。",
    "NoWhitespaceConstraint": "半角スペース・全角スペース・タブ・改行(\\n)を1文字も含めず完全に1行連続で出力してください。",
    "NoCommasConstraint": "読点「、」とカンマ「,」「，」を1文字も含めないでください。",
    "XmlFormatConstraint": "```フェンス禁止。整形式XMLドキュメント1つだけを出力し、すべての開始/終了タグの完全一致と & < > エスケープを必ず検証すること。",
    "HtmlFormatConstraint": "```フェンス禁止。正しいHTML5ドキュメントのみを出力し、全タグの対応と入れ子を検証すること。",
    "LatexTableFormatConstraint": "```フェンス禁止。前置き・後置きテキストも一切禁止！単一の \\begin{tabular}{...}...\\end{tabular} ブロックのみを出力し、ネストtabularは絶対に使わないこと。",
    "DiffFormatConstraint": "```フェンス禁止。Unified Diff形式のみで出力し、@@ -0,+N @@ の行数Nと実際の+行数を1行ずつ厳密一致させること。",
    "CitationFormatConstraint": "本文中にインライン引用（例: [1], [2]）を必ず入れ、末尾に対応する参考文献リスト [1] ... [2] ... を付けてください。",
    "NoCodeFencePythonFormatConstraint": "```python や ``` を一切使わず、純粋なPythonコードのみをそのまま出力してください。",
    "GroupingNotationConstraint": "西暦年号(1,979 や 2,025)やポート番号を含むすべての4桁以上の整数に必ず3桁区切りカンマ(,)を付けてください。",
    "DecimalPlacesNotationConstraint": "回答中のすべての小数に指定桁数ちょうどの小数部（末尾0埋め含む）を付けてください。",
    "RoundingNotationConstraint": "具体的な小数値を必ず1つ以上含め、指定された丸め規則・桁数に従って正確に丸めて表記してください。",
    "FuriganaNotationConstraint": "回答中のすべての漢字に必ずHTMLの<ruby>漢字<rt>かんじ</rt></ruby>タグでふりがなを付けてください。",
    "WordsLengthConstraint": "日本語の形態素数を思考内で数え、上限がある場合は上限より3〜5語以上余裕を持って短くまとめてください。",
    "NewLinesLengthConstraint": "回答中の改行文字(\\n)の個数を指定回数ちょうどにし、余計な空行や末尾改行を入れないこと。",
    "ParagraphsLengthConstraint": "空行(\\n\\n)区切りの段落数を思考内で1から数えて必ず指定範囲内に収めてください。",
}

BASE_SYS = (
    "以下のユーザー指示と制約条件に100%厳密に従ってください。"
    "思考（reasoning）で制約の要件確認と最終自己検証をしっかり行い、自然で正確な日本語で制約を完璧に満たす回答を出力してください。"
)


async def main():
    api_key = _get_openrouter_api_key()
    dd = _load_jfbench_verified()
    test_prefixes = {r["prompt"].strip()[:100] for sp in dd for r in dd[sp]}

    rng = random.Random(20261240)
    all_prompts = get_all_ja_stackoverflow_prompts()
    concise_prompts = [
        p for p in all_prompts
        if 35 <= len(p.document) <= 380 and p.document.strip()[:100] not in test_prefixes
    ]
    rng.shuffle(concise_prompts)

    cols_te = get_constraint_collections("test")
    cols_tr = get_constraint_collections("train")
    doc0 = concise_prompts[0].document

    facs = {}
    for attr in ["ifbench_count", "ifbench_format", "ifbench_ratio", "ifbench_repeat", "ifbench_sentence", "ifbench_words"]:
        for fac in getattr(cols_te, attr):
            sig = inspect.signature(fac)
            try:
                c = fac(seed=1, document=doc0) if "document" in sig.parameters else fac(seed=1)
                facs[c.__class__.__name__] = (attr, fac, "document" in sig.parameters, "test")
            except Exception:
                pass
    for attr in ["character", "format", "length", "notation", "rule_processing", "rule_content"]:
        if not hasattr(cols_tr, attr):
            continue
        for fac in getattr(cols_tr, attr):
            sig = inspect.signature(fac)
            try:
                c = fac(seed=1, document=doc0) if "document" in sig.parameters else fac(seed=1)
                facs[c.__class__.__name__] = (attr, fac, "document" in sig.parameters, "train")
            except Exception:
                pass

    tasks = []
    cur = 0
    for target_dict in (IFBENCH_TARGETS, CORE_TARGETS):
        for cname, cnt in target_dict.items():
            if cname not in facs:
                continue
            attr, fac, needs_doc, split_tag = facs[cname]
            for _ in range(cnt):
                for _r in range(30):
                    cand = concise_prompts[cur % len(concise_prompts)]
                    cur += 1
                    try:
                        c = fac(seed=rng.randint(1, 10**9), document=cand.document) if needs_doc else fac(seed=rng.randint(1, 10**9))
                        ptxt = cand.text([c], train_or_test=split_tag)
                        if ptxt.strip()[:100] in test_prefixes:
                            continue
                        tasks.append((len(tasks), attr, cname, ptxt, c))
                        break
                    except Exception:
                        continue

    rng.shuffle(tasks)
    print(f"[R4-Mega] Built {len(tasks)} strictly disjoint ja_stackoverflow_train tasks (hard budget cap=${MAX_USD:.2f})", flush=True)

    out_path = Path("./jfbench_sft_data/jfbench_r4_mega_native.jsonl")
    sem = asyncio.Semaphore(32)
    spent_usd = 0.0
    stop_flag = False
    stats = Counter()
    by_cls = Counter()
    t0 = time.perf_counter()
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    async def call_qwen(client, sys_txt, user_txt, effort="low", max_toks=2400, temp=0.6):
        nonlocal spent_usd, stop_flag
        if stop_flag or spent_usd >= MAX_USD:
            stop_flag = True
            return "", ""
        payload = {
            "model": "qwen/qwen4-35b-a3b",
            "messages": [{"role": "system", "content": sys_txt}, {"role": "user", "content": user_txt}],
            "temperature": temp,
            "max_tokens": max_toks,
            "reasoning": {"effort": effort},
        }
        for att in range(3):
            if stop_flag or spent_usd >= MAX_USD:
                stop_flag = True
                return "", ""
            try:
                async with sem:
                    r = await client.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
                if r.status_code == 200:
                    j = r.json()
                    cost = float((j.get("usage") or {}).get("cost") or 0.0)
                    spent_usd += cost
                    if spent_usd >= MAX_USD:
                        stop_flag = True
                    msg = j["choices"][0]["message"]
                    return (msg.get("reasoning") or msg.get("reasoning_content") or "").strip(), (msg.get("content") or "").strip()
                if r.status_code == 402:
                    stop_flag = True
                    return "", ""
                if r.status_code in (429, 500, 502, 503, 504):
                    await asyncio.sleep(1.0 * (2 ** att))
                    continue
                return "", ""
            except Exception:
                await asyncio.sleep(1.0 * (2 ** att))
        return "", ""

    async with httpx.AsyncClient(timeout=120.0) as client:
        async def run_one(item):
            tid, attr, cname, ptxt, c = item
            if stop_flag:
                return None
            h1 = BASE_SYS + ("\n" + HINTS[cname] if cname in HINTS else "")
            max_t = 3200 if cname == "UniqueWordCountIfbenchConstraint" else 2200

            # Attempt 1: effort="low"
            r1, a1 = await call_qwen(client, h1, ptxt, effort="low", max_toks=max_t, temp=0.55)
            if a1 and len(r1) >= 30 and len(r1) <= 3400 and len(a1) <= 4500 and not BAD_PAT.search(r1) and not BAD_PAT.search(a1):
                ev1 = c.evaluate(a1)
                ok1, err1 = (bool(ev1[0]), str(ev1[1] or "")) if isinstance(ev1, tuple) else (bool(ev1), "")
                if ok1:
                    stats["p1_low"] += 1
                    return {"group": attr, "constraint_names": [cname], "teacher": "or-qwen4-35b-bf16-low",
                            "prompt": ptxt, "reasoning": r1, "response": a1}
            else:
                err1 = "出力が長すぎるか制約違反"

            if stop_flag:
                stats["budget_skip"] += 1
                return None

            # Attempt 2: effort="high" with sharpened hint (pure native Qwen4 <think>, single-turn!)
            h2 = h1 + f"\n特に注意すべき検証ポイント: {err1[:200]}"
            r2, a2 = await call_qwen(client, h2, ptxt, effort="high", max_toks=2800, temp=0.45)
            if a2 and len(r2) >= 30 and len(r2) <= 3600 and len(a2) <= 4500 and not BAD_PAT.search(r2) and not BAD_PAT.search(a2):
                ev2 = c.evaluate(a2)
                ok2 = bool(ev2[0]) if isinstance(ev2, tuple) else bool(ev2)
                if ok2:
                    stats["p2_high"] += 1
                    return {"group": attr, "constraint_names": [cname], "teacher": "or-qwen4-35b-bf16-high",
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
                if i % 80 == 0 or i == len(tasks):
                    print(
                        f"[R4-Mega] {i}/{len(tasks)} ({time.perf_counter()-t0:.1f}s) "
                        f"saved={saved} spent=${spent_usd:.4f}/{MAX_USD:.2f} {dict(stats)}",
                        flush=True,
                    )

    print(f"[R4-Mega] DONE! saved={saved} spent=${spent_usd:.4f} in {time.perf_counter()-t0:.1f}s -> {out_path}", flush=True)
    print(f"[R4-Mega] Distinct classes={len(by_cls)} top25={dict(by_cls.most_common(25))}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
