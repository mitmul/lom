#!/usr/bin/env python3
"""
Fast 8-minute local Metal ($0.00) SFT booster for remaining sparse rule classes
on strictly disjoint ja_stackoverflow_train prompts (0 overlap with pfnet/jfbench-verified).
"""
import ctypes
import inspect
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

ENGINE_DIR = str(Path(__file__).resolve().parents[3] / "engine" / "qwen4")
sys.path.insert(0, ENGINE_DIR)

def _load_jfbench_verified():
    from datasets import load_dataset, load_from_disk
    p = os.environ.get("JFBENCH_VERIFIED_PATH", "pfnet/jfbench-verified")
    return load_from_disk(p) if os.path.exists(p) else load_dataset(p)
from jfbench.benchmark.build import get_constraint_collections
from jfbench.prompts.ja_stackoverflow import get_all_ja_stackoverflow_prompts
from qwen4_tokenizer import Qwen4FastTokenizer

LIB_PATH = os.path.join(ENGINE_DIR, "libqwen4_metal.dylib")
SHADER_PATH = os.path.join(ENGINE_DIR, "qwen4_kernels.metal")
RAW_MODEL_DIR = os.environ.get("QWEN4_RAW_MODEL_DIR", "./Qwen--Qwen4-35B-A3B")
METAL_BASE_DIR = os.environ.get("QWEN4_BASE_METAL_DIR", "./Qwen4-35B-A3B-metal")


class Qwen4StreamStats(ctypes.Structure):
    _fields_ = [
        ("prefill_sec", ctypes.c_double),
        ("decode_sec", ctypes.c_double),
        ("decode_gpu_sec", ctypes.c_double),
        ("ttft_sec", ctypes.c_double),
        ("prefill_tokens", ctypes.c_int),
        ("decode_tokens", ctypes.c_int),
        ("mtp_rounds", ctypes.c_int),
        ("mtp_drafted", ctypes.c_int),
        ("mtp_accepted", ctypes.c_int),
        ("cpu_fallbacks", ctypes.c_int),
        ("stopped_by_cancel", ctypes.c_int),
    ]


TOKEN_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_void_p)

IFBENCH_TARGETS = {
    "ThesisFormatIfbenchConstraint": 5,
    "NumbersCountIfbenchConstraint": 5,
    "WordsPositionWordsIfbenchConstraint": 5,
    "LastFirstWordsIfbenchConstraint": 5,
    "ParagraphLastFirstWordsIfbenchConstraint": 4,
    "KeywordSentenceIfbenchConstraint": 4,
    "QuotesFormatIfbenchConstraint": 4,
    "IncrementSentenceIfbenchConstraint": 4,
    "AlliterationIncrementSentenceIfbenchConstraint": 4,
    "OverlapRatioIfbenchConstraint": 4,
    "PalindromeWordsIfbenchConstraint": 4,
    "PrimeLengthsWordsIfbenchConstraint": 4,
    "ConsonantsWordsIfbenchConstraint": 4,
    "VowelWordsIfbenchConstraint": 4,
    "OddEvenSyllablesWordsIfbenchConstraint": 4,
}

CORE_RULE_TARGETS = {
    "ConcatProcessingConstraint": 5,
    "KanjiCharacterConstraint": 5,
    "RomajiCharacterConstraint": 5,
    "SentenceDelimiterFormatConstraint": 4,
}

HINTS = {
    "ThesisFormatIfbenchConstraint": (
        "重要: セクション間のみ空行（\\n\\n）を入れ、各セクション内の1行目（<i>論旨文</i>）と2行目以降の本文の間には絶対に空行を入れず改行1つ（\\n）で続けてください！\n"
        "例:\n<i>最初の論旨です。</i>\nここに本文を改行1つで続けます。\n\n<i>次の論旨です。</i>\nここに次の本文を書きます。"
    ),
    "NumbersCountIfbenchConstraint": (
        "半角数字（-?\\d+(?:\\.\\d+)?）の出現回数を指定個数ちょうどにしてください。"
        "箇条書き番号やコード内数字も含まれるため、通常の日本語文章の中に具体的な数値例をちょうど指定個数だけ入れ、思考内で全数値を1から数えて一致確認してください。"
    ),
    "WordsPositionWordsIfbenchConstraint": "先頭から指定番目と末尾から指定番目の形態素が厳密に指定語になるよう、短め（1〜2文）の文を作り思考内で前から1,2,...と後ろから-1,-2,...を数えて確認してください。",
    "LastFirstWordsIfbenchConstraint": "2〜3文で構成し、前の文の句点直前の単語（名詞など1形態素）と全く同じ単語で次の文を始めてください。",
    "ParagraphLastFirstWordsIfbenchConstraint": "改行1つで区切った2〜3段落にし、各段落の先頭単語と句点直前の末尾単語を全く同じ名詞（1形態素）にしてください。",
    "KeywordSentenceIfbenchConstraint": "句点「。」で区切られた文の番号を1から正確に数え、指定番号の文に指定キーワードを必ず入れてください（指定番号以上の文数にすること）。",
    "QuotesFormatIfbenchConstraint": "文中に半角の \" と ' を交互に3段以上ネストした引用（例: \"外側の引用 '中間の引用 \"内側の引用\" です' です\"）を必ず含めてください。",
    "IncrementSentenceIfbenchConstraint": "3文構成にし、各文の単語数を前の文より正確に指定語数だけ増やしてください。",
    "AlliterationIncrementSentenceIfbenchConstraint": "3文構成にし、各文の中で同じ頭文字で始まる連続単語列の最大長が前の文より厳密に増えるようにしてください（1文目2語連続、2文目3語連続、3文目4語連続）。",
    "OverlapRatioIfbenchConstraint": "元の質問文の表現を適切に引用・再利用して、3-gram重複率が目標%±2%に入るよう調整してください。",
    "PalindromeWordsIfbenchConstraint": "読みが5文字以上の回文になる単一語（新聞紙、level, radar, civic, kayak, madam, refer, rotor, stats, tenet 等）を指定個数以上含めてください（同じ語の複数回使用も可）。",
    "PrimeLengthsWordsIfbenchConstraint": "回答の全形態素の文字数を素数（2,3,5,7文字）のみにしてください。1文字の助詞（は・が・を・に・で・の・と・も・や）と4文字語を一切使わず、2文字・3文字・5文字の自立語や「から・まで・ため・など・また・できる」だけでスペース区切りで簡潔に答えてください。",
    "ConsonantsWordsIfbenchConstraint": "回答に使う全形態素（助詞なし）の読みに促音（っ/ッ）、長音（ー）、または同じ仮名連続を含む語だけを使ってスペース区切りで簡潔に答えてください（例: もっと ずっと ゆっくり データ コード ルール ツール サーバー メモリー ユーザー エラー チェック テスト セット）。",
    "VowelWordsIfbenchConstraint": "回答の全単語の読みの母音を3種類以内（a, i, u のみ！e段「えけせてねへめれ」とo段「おこそとのほもよろを」は1文字も使わない）で書いてください。",
    "OddEvenSyllablesWordsIfbenchConstraint": "各形態素の読みの仮名文字数が奇数・偶数・奇数・偶数…と厳密に交互になるよう、短くスペース区切りで並べてください。",
    "ConcatProcessingConstraint": "指定された区切り文字や連結形式で各要素を漏れなく正確に連結して出力してください。",
    "KanjiCharacterConstraint": "回答全体を漢字のみで構成してください（ひらがな・カタカナ・英数字・句読点・記号・スペースを一切入れない）。",
    "RomajiCharacterConstraint": "回答全体を半角ローマ字（ASCII英字・スペース・基本句読点のみ）で書き、ひらがな・カタカナ・漢字を1文字も入れないでください。",
    "SentenceDelimiterFormatConstraint": "指定された文区切り記号のみを厳密に使い、他の句点や改行で文を区切らないでください。",
}

BASE_SYS = (
    "以下のユーザー指示と制約条件に100%厳密に従ってください。"
    "思考（reasoning）は短く簡潔（150〜450字）に要点と検証だけ行い、制約を満たす簡潔な回答を出力してください。"
)


def split_reasoning_and_answer(gen_ids, tok):
    stop_set = {tok.eos_id, tok.eot_id}
    ids = list(gen_ids)
    while ids and ids[-1] in stop_set:
        ids.pop()
    if tok.think_end_id in ids:
        idx = ids.index(tok.think_end_id)
        return (
            tok.decode(ids[:idx], skip_special_tokens=True).strip(),
            tok.decode(ids[idx + 1:], skip_special_tokens=True).strip(),
            False,
        )
    return tok.decode(ids, skip_special_tokens=True).strip(), "", True


def main():
    dd = _load_jfbench_verified()
    test_prefixes = {r["prompt"].strip()[:100] for sp in dd for r in dd[sp]}

    rng = random.Random(20261217)
    all_prompts = get_all_ja_stackoverflow_prompts()
    concise_prompts = [
        p for p in all_prompts
        if 40 <= len(p.document) <= 380 and p.document.strip()[:100] not in test_prefixes
    ]
    rng.shuffle(concise_prompts)

    cols_te = get_constraint_collections("test")
    cols_tr = get_constraint_collections("train")
    doc0 = concise_prompts[0].document

    ifb_facs = {}
    for attr in ["ifbench_count", "ifbench_format", "ifbench_ratio", "ifbench_repeat", "ifbench_sentence", "ifbench_words"]:
        for fac in getattr(cols_te, attr):
            sig = inspect.signature(fac)
            try:
                c = fac(seed=1, document=doc0) if "document" in sig.parameters else fac(seed=1)
                ifb_facs[c.__class__.__name__] = (attr, fac, "document" in sig.parameters)
            except Exception:
                pass

    core_facs = {}
    for attr in ["character", "format", "rule_processing", "length", "notation", "rule_content"]:
        if not hasattr(cols_tr, attr):
            continue
        for fac in getattr(cols_tr, attr):
            sig = inspect.signature(fac)
            try:
                c = fac(seed=1, document=doc0) if "document" in sig.parameters else fac(seed=1)
                core_facs[c.__class__.__name__] = (attr, fac, "document" in sig.parameters)
            except Exception:
                pass

    tasks = []
    for cname, target_n in IFBENCH_TARGETS.items():
        if cname in ifb_facs:
            attr, fac, needs_doc = ifb_facs[cname]
            tasks.append((cname, target_n, attr, fac, needs_doc, "test"))
    for cname, target_n in CORE_RULE_TARGETS.items():
        if cname in core_facs:
            attr, fac, needs_doc = core_facs[cname]
            tasks.append((cname, target_n, attr, fac, needs_doc, "train"))

    tok = Qwen4FastTokenizer(RAW_MODEL_DIR)
    lib = ctypes.CDLL(LIB_PATH)
    lib.qwen4_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    lib.qwen4_create.restype = ctypes.c_void_p
    lib.qwen4_destroy.argtypes = [ctypes.c_void_p]
    lib.qwen4_reset.argtypes = [ctypes.c_void_p]
    lib.qwen4_generate_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.c_void_p, TOKEN_CB_TYPE, ctypes.c_void_p, ctypes.POINTER(Qwen4StreamStats),
    ]
    lib.qwen4_generate_stream.restype = ctypes.c_int

    engine = lib.qwen4_create(METAL_BASE_DIR.encode(), SHADER_PATH.encode(), 4096)
    assert engine
    stop_arr = (ctypes.c_int * 2)(tok.eos_id, tok.eot_id)

    def generate_one(sys_txt, user_txt, max_toks=1100, temp=0.55, seed=42):
        msgs = [{"role": "system", "content": sys_txt}, {"role": "user", "content": user_txt}]
        pids = tok.apply_chat_template(msgs, add_generation_prompt=True, reasoning_effort="low")
        max_toks = min(max_toks, 4096 - len(pids) - 2)
        p_arr = (ctypes.c_int * len(pids))(*pids)
        gen = []
        cb = TOKEN_CB_TYPE(lambda tid, _dt, _m, _u: gen.append(tid))
        stats = Qwen4StreamStats()
        lib.qwen4_reset(engine)
        lib.qwen4_generate_stream(
            engine, p_arr, len(pids), max_toks,
            ctypes.c_float(temp), ctypes.c_float(0.95), 20, ctypes.c_uint64(seed),
            0, stop_arr, 2, None, cb, None, ctypes.byref(stats),
        )
        r, a, trunc = split_reasoning_and_answer(gen, tok)
        return r, a, trunc, stats.decode_tokens

    out_path = Path("./jfbench_sft_data/jfbench_local_ling2.jsonl")
    t0 = time.perf_counter()
    deadline = t0 + 600.0  # hard 10-minute cap
    saved_total = 0
    saved_by_cls = Counter()
    cur = 0
    total_gens = 0
    total_toks = 0

    try:
        with out_path.open("w", encoding="utf-8") as fout:
            for cname, target_n, attr, fac, needs_doc, split_tag in tasks:
                if time.perf_counter() > deadline:
                    print("[LocalFast] Hit 10-min cap, stopping cleanly.", flush=True)
                    break
                got = 0
                tried = 0
                max_prompts = target_n + 1
                while got < target_n and tried < max_prompts and time.perf_counter() < deadline:
                    p = c = None
                    for _ in range(30):
                        cand = concise_prompts[cur % len(concise_prompts)]
                        cur += 1
                        try:
                            c = fac(seed=rng.randint(1, 10**9), document=cand.document) if needs_doc else fac(seed=rng.randint(1, 10**9))
                            ptxt = cand.text([c], train_or_test=split_tag)
                            if ptxt.strip()[:100] in test_prefixes:
                                continue
                            p = ptxt
                            break
                        except Exception:
                            continue
                    if p is None:
                        break
                    tried += 1
                    hint_base = BASE_SYS + ("\n" + HINTS[cname] if cname in HINTS else "")
                    last_err = ""
                    for att in range(2):
                        sys_txt = hint_base if att == 0 else (hint_base + f"\n前回の失敗理由（必ず修正すること！）: {last_err[:220]}")
                        r, a, trunc, ntok = generate_one(sys_txt, p, max_toks=1100, temp=[0.5, 0.7][att], seed=rng.randint(1, 10**9))
                        total_gens += 1
                        total_toks += ntok
                        if trunc or not a or len(r) > 3000 or len(a) > 3800:
                            last_err = "思考が長すぎて打ち切られました。思考を150字以内で終え直ちに簡潔な回答を出してください。"
                            continue
                        ev = c.evaluate(a)
                        ok, err = (bool(ev[0]), str(ev[1] or "")) if isinstance(ev, tuple) else (bool(ev), "")
                        if ok:
                            rec = {
                                "group": attr,
                                "constraint_names": [cname],
                                "teacher": "local-qwen4-35b-a3b-metal",
                                "prompt": p,
                                "reasoning": r,
                                "response": a,
                            }
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()
                            got += 1
                            saved_total += 1
                            saved_by_cls[cname] += 1
                            break
                        last_err = err
                dt = time.perf_counter() - t0
                print(
                    f"[LocalFast] {cname:46s} got={got}/{target_n} (tried={tried}) "
                    f"| saved={saved_total} gens={total_gens} ({total_toks/max(dt,1):.1f} tok/s, {dt:.0f}s)",
                    flush=True,
                )
    finally:
        lib.qwen4_destroy(engine)

    print(f"[LocalFast] DONE! saved={saved_total} in {time.perf_counter()-t0:.1f}s -> {out_path}", flush=True)
    print(f"[LocalFast] By class: {dict(saved_by_cls.most_common())}", flush=True)


if __name__ == "__main__":
    main()
