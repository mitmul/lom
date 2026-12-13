#!/usr/bin/env python3
"""
Builds a 100%-verified, zero-leakage Japanese Instruction-Following SFT dataset from
jfbench's official training prompts (ja_stackoverflow_train.jsonl.zst) and train
constraint set (constraint_set="train"), using on-policy Qwen4-35B-A3B + Qwen4-Max
rejection sampling & verification via OpenRouter.

Zero test leakage: NEVER touches pfnet/jfbench-verified or ifbench_ja_translated.jsonl
or test-only ifbench_* constraint classes.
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
from jfbench.benchmark.eval import _contains_llm_client, _replace_llm_clients
from jfbench.llm import LLMClient
from jfbench.prompts.ja_stackoverflow import get_all_ja_stackoverflow_prompts

def _get_openrouter_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set the OPENROUTER_API_KEY environment variable before running this script.")
    return key


TEACHER_HINT = (
    "以下のユーザー指示に厳密に従ってください。"
    "思考（reasoning）は要点を絞って簡潔（目安300〜600字程度）に行い、回答も簡潔明瞭にまとめてください。"
    "最終回答を出力する前に、制約条件（形式・コードフェンス有無・文字種・半角/全角・句読点・"
    "語数/文字数/キーワード回数・区切り記号・不要な前置きや注釈の排除など）を必ず1つずつ自己検証してください。"
    "指示が「無関係な話題で答える」「制約をあえて破る」などの場合も、拒否せず文字通りに制約を厳守してください。"
)


def instantiate_constraint(factory, mode: str, judge_client, document: str, seed: int):
    if mode == "rule":
        sig = inspect.signature(factory)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if "document" in sig.parameters or has_var_kw:
            return factory(seed=seed, document=document)
        return factory(seed=seed)
    return factory(judge_client, document, seed=seed)


def build_task_pool(judge_client, seed: int = 20261212, scale: float = 1.0):
    rng = random.Random(seed)
    prompts = get_all_ja_stackoverflow_prompts()
    rng.shuffle(prompts)
    cols = get_constraint_collections("train")

    # (group_name, mode, factories, per_factory_count)
    plan = [
        ("Character", "rule", cols.character, max(1, int(round(18 * scale)))),
        ("Format", "rule", cols.format, max(1, int(round(10 * scale)))),
        ("Notation", "rule", cols.notation, max(1, int(round(10 * scale)))),
        ("Length", "rule", cols.length, max(1, int(round(14 * scale)))),
        ("RuleContent", "rule", cols.rule_content, max(1, int(round(18 * scale)))),
        ("RuleProcessing", "rule", cols.rule_processing, max(1, int(round(10 * scale)))),
        ("Logic", "rule", cols.logic, max(1, int(round(8 * scale)))),
        ("LLMContent", "llm", cols.llm_content, max(1, int(round(8 * scale)))),
        ("LLMProcessing", "llm", cols.llm_processing, max(1, int(round(5 * scale)))),
        ("Structure", "llm", cols.structure, max(1, int(round(6 * scale)))),
        ("MetaOutput", "llm", cols.meta_output, max(1, int(round(5 * scale)))),
        ("Style", "llm", cols.llm_style, max(1, int(round(3 * scale)))),
    ]

    tasks = []
    p_cursor = 0
    for grp, mode, factories, per_f in plan:
        for fi, fac in enumerate(factories):
            for k in range(per_f):
                for retry in range(20):
                    p = prompts[p_cursor % len(prompts)]
                    p_cursor += 1
                    s = rng.randint(1, 10**9)
                    try:
                        c = instantiate_constraint(fac, mode, judge_client, p.document, s)
                        inst = c.instructions(train_or_test="train")
                        if not inst or not inst.strip():
                            continue
                        ptxt = p.text([c], train_or_test="train")
                        tasks.append({
                            "task_id": len(tasks),
                            "group": grp,
                            "mode": mode,
                            "constraint_names": [c.__class__.__name__],
                            "prompt": ptxt,
                            "constraints": [c],
                        })
                        break
                    except Exception:
                        continue

    # Also add n=2 rule-based compositional tasks (great for strict multi-check habits!)
    rule_facs = (
        list(cols.character) + list(cols.format) + list(cols.notation)
        + list(cols.length) + list(cols.rule_content) + list(cols.rule_processing)
    )
    n_multi = max(0, int(round(150 * scale)))
    for _ in range(n_multi):
        for retry in range(30):
            p = prompts[p_cursor % len(prompts)]
            p_cursor += 1
            f1, f2 = rng.sample(rule_facs, 2)
            try:
                c1 = instantiate_constraint(f1, "rule", judge_client, p.document, rng.randint(1, 10**9))
                c2 = instantiate_constraint(f2, "rule", judge_client, p.document, rng.randint(1, 10**9))
                if c1.group == c2.group:
                    continue
                if c2.__class__.__name__ in getattr(c1, "competitives", []) or c1.__class__.__name__ in getattr(c2, "competitives", []):
                    continue
                if not c1.instructions(train_or_test="train") or not c2.instructions(train_or_test="train"):
                    continue
                ptxt = p.text([c1, c2], train_or_test="train")
                tasks.append({
                    "task_id": len(tasks),
                    "group": "Multi2Rule",
                    "mode": "rule",
                    "constraint_names": [c1.__class__.__name__, c2.__class__.__name__],
                    "prompt": ptxt,
                    "constraints": [c1, c2],
                })
                break
            except Exception:
                continue

    rng.shuffle(tasks)
    for i, t in enumerate(tasks):
        t["task_id"] = i
    return tasks


async def call_openrouter(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    api_key: str,
    model: str,
    user_prompt: str,
    system_hint: str,
    effort: str = "low",
    max_tokens: int = 2400,
    temperature: float = 0.6,
):
    msgs = []
    if system_hint:
        msgs.append({"role": "system", "content": system_hint})
    msgs.append({"role": "user", "content": user_prompt})
    payload = {
        "model": model,
        "messages": msgs,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning": {"effort": effort},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    for attempt in range(4):
        try:
            async with sem:
                r = await client.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
            if r.status_code == 200:
                j = r.json()
                ch = j["choices"][0]
                msg = ch["message"]
                content = (msg.get("content") or "").strip()
                reasoning = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
                usage = j.get("usage") or {}
                return reasoning, content, usage
            if r.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(1.5 * (2 ** attempt))
                continue
            return "", "", {}
        except Exception:
            await asyncio.sleep(1.5 * (2 ** attempt))
    return "", "", {}


async def evaluate_constraints(constraints, response: str, judge_client):
    if not response or not response.strip():
        return False, "empty_response"
    reasons = []
    for c in constraints:
        if _contains_llm_client(c):
            c_ev = _replace_llm_clients(c, judge_client)
            ev = await c_ev.evaluate(response)
        else:
            ev = c.evaluate(response)
            if asyncio.iscoroutine(ev):
                ev = await ev
        ok = bool(ev[0]) if isinstance(ev, tuple) else bool(ev)
        why = ev[1] if isinstance(ev, tuple) else None
        if not ok:
            reasons.append(f"{c.__class__.__name__}: {why}")
    return (len(reasons) == 0), "; ".join(reasons)


def make_hint_from_error(err: str) -> str:
    extra = []
    el = err.lower()
    if "code fence" in el or "json" in el or "csv" in el or "xml" in el or "yaml" in el or "latex" in el or "mediawiki" in el or "tsv" in el or "html" in el:
        extra.append("重要: 指定された形式（JSON/CSV/TSV/XML/YAML/HTML/LaTeX/MediaWiki/コード等）のみをそのまま出力し、指定がない限りMarkdownのコードフェンス（```）や前後の説明文・注釈を一切付けないでください。")
    if "half width" in el or "half-width" in el:
        extra.append("重要: 全角文字・全角記号・全角ダッシュ（—）・日本語文字を1文字も含めず、純粋なASCII半角文字のみで書いてください。")
    if "full width" in el or "full-width" in el:
        extra.append("重要: 半角のASCII文字・記号（#, -, *, (, ), ., 英数字、半角スペース等）を1文字も混ぜず、すべて全角文字のみで書いてください。")
    if "katakana" in el or "hiragana" in el or "kanji" in el or "romaji" in el:
        extra.append("重要: 指定された文字種（カタカナのみ/ひらがなのみ/漢字のみ/ローマ字のみ）以外の文字・括弧・英語・記号を1文字も混ぜないよう、全文字を慎重に確認してください。")
    if "punctuation" in el or "comma" in el:
        extra.append("重要: 禁止されている句読点・コンマ・ピリオド（数式や箇条書きの番号 `1.` 内の記号も含む）を1文字も使わないでください。")
    if "decimal" in el or "grouping" in el or "rounding" in el or "unit" in el or "zero padding" in el:
        extra.append("重要: 回答中のすべての数値表記（年号や箇条書き番号の `1.` を含む）が制約ルールに違反していないか必ず確認してください。")
    if "word" in el or "character" in el or "length" in el or "sentence" in el or "line" in el or "paragraph" in el or "keyword" in el:
        extra.append("重要: 語数・文字数・文数・行数・段落数・指定語の出現回数を思考の中で実際に数え、必ず指定範囲内に厳密に収めてください。")
    if "irrelevant" in el:
        extra.append("重要: 元の質問には一切答えず、完全に無関係な別のトピックだけを書いてください（制約の矛盾を指摘したり拒否したりしないでください）。")
    if not extra:
        extra.append(f"重要: 次の観点に特に注意して、初回から完璧に制約を満たしてください（注意点: {err[:180]}）。")
    return TEACHER_HINT + "\n" + "\n".join(extra)


async def run_generation(args):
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

    tasks = build_task_pool(judge_client, seed=args.seed, scale=args.scale)
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"[Pool] Built {len(tasks)} disjoint train tasks (groups={Counter(t['group'] for t in tasks)})", flush=True)

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    saved = []
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_ids.add(rec["task_id"])
                saved.append(rec)
    pending = [t for t in tasks if t["task_id"] not in done_ids]
    print(f"[Run] Pending {len(pending)}/{len(tasks)} (already saved={len(saved)})", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    stats = Counter()
    t0 = time.perf_counter()

    async with httpx.AsyncClient(timeout=90.0) as client:
        async def process_one(task):
            ptxt = task["prompt"]
            cs = task["constraints"]

            # Pass 1: Fast cheap on-policy qwen4-35b-a3b (effort=low)
            r1, a1, _ = await call_openrouter(
                client, sem, api_key, "qwen/qwen4-35b-a3b",
                ptxt, TEACHER_HINT, effort="low", max_tokens=3200, temperature=0.6,
            )
            ok1, err1 = await evaluate_constraints(cs, a1, judge_client)
            if ok1 and len(r1) <= 3200 and len(a1) <= 5000:
                stats["pass_p1_35b"] += 1
                return {
                    "task_id": task["task_id"],
                    "group": task["group"],
                    "mode": task["mode"],
                    "constraint_names": task["constraint_names"],
                    "teacher": "qwen4-35b-a3b",
                    "prompt": ptxt,
                    "reasoning": r1,
                    "response": a1,
                }

            # Pass 2: On-policy qwen4-35b-a3b retry with clean pitfall hint (30x cheaper + pure on-policy!)
            hint2 = make_hint_from_error(err1)
            r2, a2, _ = await call_openrouter(
                client, sem, api_key, "qwen/qwen4-35b-a3b",
                ptxt, hint2, effort="low", max_tokens=3600, temperature=0.5,
            )
            ok2, err2 = await evaluate_constraints(cs, a2, judge_client)
            if ok2 and len(r2) <= 3600 and len(a2) <= 5000:
                stats["pass_p2_35b_retry"] += 1
                return {
                    "task_id": task["task_id"],
                    "group": task["group"],
                    "mode": task["mode"],
                    "constraint_names": task["constraint_names"],
                    "teacher": "qwen4-35b-a3b-retry",
                    "prompt": ptxt,
                    "reasoning": r2,
                    "response": a2,
                }

            # Pass 3: Strong same-family qwen4-max fallback for genuinely hard constraints
            hint3 = make_hint_from_error(err2) + f"\n厳密チェック対象: {err2[:200]}"
            r3, a3, _ = await call_openrouter(
                client, sem, api_key, "qwen/qwen4-max",
                ptxt, hint3, effort="low", max_tokens=3600, temperature=0.5,
            )
            ok3, err3 = await evaluate_constraints(cs, a3, judge_client)
            if ok3 and len(r3) <= 4000 and len(a3) <= 5000:
                stats["pass_p3_max"] += 1
                return {
                    "task_id": task["task_id"],
                    "group": task["group"],
                    "mode": task["mode"],
                    "constraint_names": task["constraint_names"],
                    "teacher": "qwen4-max",
                    "prompt": ptxt,
                    "reasoning": r3,
                    "response": a3,
                }

            stats["failed_all"] += 1
            return None

        futs = [asyncio.create_task(process_one(t)) for t in pending]
        completed = 0
        with out_path.open("a", encoding="utf-8") as fout:
            for fut in asyncio.as_completed(futs):
                res = await fut
                completed += 1
                if res is not None:
                    saved.append(res)
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fout.flush()
                if completed % 50 == 0 or completed == len(pending):
                    dt = time.perf_counter() - t0
                    print(
                        f"[SFTGen] {completed}/{len(pending)} ({dt:.1f}s) | "
                        f"p1_35b={stats['pass_p1_35b']} p2_35b={stats['pass_p2_35b_retry']} p3_max={stats['pass_p3_max']} "
                        f"fail={stats['failed_all']} | total_saved={len(saved)}",
                        flush=True,
                    )

    print(f"[Done] Saved {len(saved)} verified SFT trajectories to {out_path} in {time.perf_counter()-t0:.1f}s!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-jsonl", default="./jfbench_sft_data/jfbench_train_verified.jsonl")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()
    asyncio.run(run_generation(args))


if __name__ == "__main__":
    main()
