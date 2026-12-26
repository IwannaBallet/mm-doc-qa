"""Reference log-probs for DPO pairs, computed once with a given adapter (e.g. the SFT adapter).

DPO on top of SFT should compare the policy against the SFT model, not the base model. With LoRA, switching the
adapter off gives the base model, so the reference values are computed here beforehand and stored in each pair
(ref_c, ref_r); train_dpo.py uses them when they are present. This also halves the forward passes during training.

  python scripts/ref_logps.py --pairs pairs.jsonl --adapter adapters/sft --docs data/tat_docs --out pairs_ref.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from dpo_lib import completion_logprob, encode, load_model, messages_for  # noqa: E402
from inputs import build_input  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--adapter", default=None, help="reference = base model + this adapter (None: base model)")
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--quant", default="4bit")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)
    ap.add_argument("--max-pairs", type=int, default=None, help="random subset (same seed rule as train_dpo.py)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import torch

    pairs = [json.loads(l) for l in a.pairs.read_text(encoding="utf-8").splitlines() if l.strip()]
    random.Random(a.seed).shuffle(pairs)
    pairs = pairs[: a.max_pairs]
    model, processor = load_model(a.model, quant=a.quant, dtype=a.dtype, max_pixels=a.max_pixels, adapter=a.adapter)
    model.eval()
    t0 = time.perf_counter()
    with a.out.open("w", encoding="utf-8") as f, torch.no_grad():
        for n, p in enumerate(pairs, 1):
            imgs = build_input("C", a.docs, p["doc_uid"], a.cache)["images"]
            msgs = messages_for(p["question"], None, imgs)
            enc_c, n_c = encode(processor, msgs, p["chosen"])
            enc_r, n_r = encode(processor, msgs, p["rejected"])
            p = {**p, "ref_c": completion_logprob(model, enc_c, n_c).item(),
                 "ref_r": completion_logprob(model, enc_r, n_r).item()}
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
            if n % 25 == 0:
                print(f"[ref] {n}/{len(pairs)} {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    print("REF", json.dumps({"pairs": len(pairs), "minutes": round((time.perf_counter() - t0) / 60, 1),
                             "adapter": a.adapter}))


if __name__ == "__main__":
    main()
