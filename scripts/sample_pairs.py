"""Build DPO preference pairs from the model's own answers (on-policy).

For each pool question the base model answers K times with sampling. Each answer is scored
against the gold answer with the same scorer as the evaluation (src/evaluate.py).
  - natural pair : one correct answer (chosen) vs one wrong answer (rejected) to the same question
  - scale pair   : a correct answer (chosen) vs the same answer with its "scale" field changed
                   (rejected). Targets the most common error in stage 1 (wrong thousand/million).

  python scripts/sample_pairs.py --pool data/pool.json --docs data/tat_docs --cache cache \
      --model Qwen/Qwen2.5-VL-3B-Instruct --k 4 --out runs/samples.jsonl --pairs data/pairs.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from dpo_lib import encode, load_model, messages_for  # noqa: E402
from evaluate import parse_pred_lenient, score  # noqa: E402
from inputs import build_input  # noqa: E402
from tatdqa import load_sample  # noqa: E402

SCALES = ["", "thousand", "million", "billion", "percent"]
SCALE_RE = re.compile(r'("scale"\s*:\s*")([^"]*)(")')


def judge(text: str, it) -> dict:
    ans, sc, parsed, how = parse_pred_lenient(text)
    s = score(it.answer, it.scale, ans, sc) if parsed else {"em": 0.0, "f1": 0.0, "value_ok": 0.0, "scale_ok": 0.0}
    return {"em": s["em"], "f1": s["f1"], "value_ok": s.get("value_ok", 0.0), "parsed": parsed, "how": how}


def scale_field(text: str):
    """The scale value in the answer's last JSON 'scale' field, or None if there is none."""
    m = SCALE_RE.findall(text)
    return m[-1][1] if m else None


def flip_scale(text: str, gold_scale: str, rng: random.Random) -> str | None:
    """Same answer text with a different scale in its final JSON line; None if there is no scale field."""
    m = list(SCALE_RE.finditer(text))
    if not m:
        return None
    last = m[-1]
    options = [s for s in SCALES if s != (gold_scale or "") and s != last.group(2)]
    if gold_scale == "percent" or last.group(2) == "percent":
        options = [s for s in options if s != "percent"]
    if not options:
        return None
    new = rng.choice(options)
    return text[:last.start(2)] + new + text[last.end(2):]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--quant", default="4bit")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True, help="all sampled answers (jsonl, resumable)")
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--max-natural-per-q", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=None, help="stop sampling after this long, keep what is done")
    ap.add_argument("--dry", action="store_true", help="no model: fake answers, for CPU tests")
    ap.add_argument("--pairs-only", action="store_true", help="no model: rebuild pairs from an existing --out file")
    ap.add_argument("--strict-chosen", action="store_true",
                    help="a chosen answer must also carry the gold scale in its JSON 'scale' field (v2). Without it, "
                         "a lenient match like answer '1,169 million' + scale '' is a chosen answer, and the scale "
                         "pairs then teach the model to leave the scale field empty")
    ap.add_argument("--shard", default=None, help="i/n: sample only every n-th question starting at i (one GPU each)")
    ap.add_argument("--sft-out", type=Path, default=None,
                    help="also write SFT examples: correct answers (same chosen rule as the pairs), --sft-per-q each")
    ap.add_argument("--sft-per-q", type=int, default=1)
    a = ap.parse_args()

    items = load_sample(a.pool)[: a.limit]
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        items = items[i::n]
    rng = random.Random(a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        done = {json.loads(l)["qid"] for l in a.out.read_text(encoding="utf-8").splitlines() if l.strip()}

    if a.pairs_only:
        items_left = []
    else:
        items_left = items
    if not a.dry and not a.pairs_only:
        import torch
        model, processor = load_model(a.model, quant=a.quant, dtype=a.dtype, max_pixels=a.max_pixels)
        model.eval()
    start = time.perf_counter()
    with a.out.open("a", encoding="utf-8") as f:
        for n, it in enumerate(items_left, 1):
            if it.qid in done:
                continue
            if a.max_minutes and (time.perf_counter() - start) / 60 > a.max_minutes:
                print(f"[sample] time budget reached after {n - 1} questions", flush=True)
                break
            inp = build_input("C", a.docs, it.doc_uid, a.cache)
            t0 = time.perf_counter()
            if a.dry:
                gold = it.answer[0] if isinstance(it.answer, list) else it.answer
                texts = [f'Step.\n{{"answer": {json.dumps(gold)}, "scale": "{it.scale}"}}',
                         '{"answer": "0", "scale": ""}'] * (a.k // 2)
            else:
                msgs = messages_for(it.question, None, inp["images"])
                enc, n_prompt = encode(processor, msgs)
                enc = {k: v.to(model.device) for k, v in enc.items()}
                with torch.no_grad():
                    out = model.generate(**enc, do_sample=True, temperature=a.temperature, top_p=0.95,
                                         num_return_sequences=a.k, max_new_tokens=a.max_new_tokens)
                texts = [processor.decode(o[n_prompt:], skip_special_tokens=True) for o in out]
            secs = time.perf_counter() - t0
            rec = {"qid": it.qid, "answer_type": it.answer_type, "secs": round(secs, 2),
                   "samples": [{"text": t, **judge(t, it)} for t in texts]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0:
                print(f"[sample] {n}/{len(items)}", flush=True)

    # ---- pairs ----
    by_q = {it.qid: it for it in items}
    recs = [json.loads(l) for l in a.out.read_text(encoding="utf-8").splitlines() if l.strip()]
    sft = []
    pairs, stats = [], {"questions": 0, "any_right": 0, "mixed": 0, "natural": 0, "scale": 0}
    for r in recs:
        it = by_q.get(r["qid"])
        if it is None:
            continue
        stats["questions"] += 1
        right = [s for s in r["samples"] if s["em"] == 1.0]
        if a.strict_chosen:
            right = [s for s in right if scale_field(s["text"]) == (it.scale or "")]
        wrong = [s for s in r["samples"] if s["em"] == 0.0 and s["parsed"]] or \
                [s for s in r["samples"] if s["em"] == 0.0]
        if right:
            stats["any_right"] += 1
            if a.sft_out is not None:
                uniq = list({s["text"]: s for s in right}.values())
                rng.shuffle(uniq)
                for s in uniq[: a.sft_per_q]:
                    sft.append({"qid": it.qid, "question": it.question, "doc_uid": it.doc_uid,
                                "answer_type": it.answer_type, "kind": "sft", "chosen": s["text"]})
        base = {"qid": it.qid, "question": it.question, "doc_uid": it.doc_uid, "answer_type": it.answer_type}
        if right and wrong:
            stats["mixed"] += 1
            rng.shuffle(wrong)
            for w in wrong[: a.max_natural_per_q]:
                pairs.append({**base, "kind": "natural", "chosen": rng.choice(right)["text"], "rejected": w["text"]})
                stats["natural"] += 1
        if right:
            c = rng.choice(right)["text"]
            flipped = flip_scale(c, it.scale, rng)
            if flipped and flipped != c:
                pairs.append({**base, "kind": "scale", "chosen": c, "rejected": flipped})
                stats["scale"] += 1
    rng.shuffle(pairs)
    a.pairs.parent.mkdir(parents=True, exist_ok=True)
    a.pairs.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    if a.sft_out is not None:
        rng.shuffle(sft)
        a.sft_out.parent.mkdir(parents=True, exist_ok=True)
        a.sft_out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sft), encoding="utf-8")
        stats["sft"] = len(sft)
    sample_em = sum(s["em"] for r in recs for s in r["samples"]) / max(1, sum(len(r["samples"]) for r in recs))
    stats["sample_em"] = round(sample_em, 4)
    stats["avg_secs"] = round(sum(r["secs"] for r in recs) / max(1, len(recs)), 2)
    print("PAIRS", json.dumps(stats))


if __name__ == "__main__":
    main()
