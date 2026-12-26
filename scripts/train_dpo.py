"""LoRA DPO on page-image QA pairs (stage 3, small version).

  python scripts/train_dpo.py --pairs data/pairs.jsonl --docs data/tat_docs --cache cache \
      --model Qwen/Qwen2.5-VL-3B-Instruct --out adapters/dpo_lora
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from dpo_lib import completion_logprob, cosine_lr, dpo_loss, encode, load_model, messages_for  # noqa: E402
from inputs import build_input  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--quant", default="4bit")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-pairs", type=int, default=None)
    ap.add_argument("--sft-weight", type=float, default=0.0,
                    help="add w * mean token NLL of the chosen answer (RPO-style), so the model keeps its reasoning format")
    ap.add_argument("--init-adapter", default=None, help="start from this LoRA adapter (e.g. the SFT one)")
    ap.add_argument("--sft-only", action="store_true",
                    help="supervised fine-tuning on 'chosen' only (mean token NLL), no reference model; "
                         "the input lines need question, doc_uid and chosen")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=None, help="stop training after this long and save")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import torch

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    pairs = [json.loads(l) for l in a.pairs.read_text(encoding="utf-8").splitlines() if l.strip()]
    random.shuffle(pairs)  # the file is ordered by question; cap a random subset, not the first questions
    pairs = pairs[: a.max_pairs]
    print(f"pairs {len(pairs)}:", {k: sum(p.get('kind') == k for p in pairs) for k in ('natural', 'scale', 'sft')},
          "precomputed ref:", sum("ref_c" in p for p in pairs), flush=True)

    model, processor = load_model(a.model, quant=a.quant, dtype=a.dtype, max_pixels=a.max_pixels,
                                  train=True, adapter=a.init_adapter, lora_r=a.lora_r, lora_alpha=2 * a.lora_r)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total_steps = max(1, (len(pairs) * a.epochs) // a.grad_accum)
    warmup = max(1, total_steps // 10)

    log, step, t0 = [], 0, time.perf_counter()
    acc_loss = acc_hit = acc_margin = 0.0
    model.train()
    stop = False
    for ep in range(a.epochs):
        if stop:
            break
        order = list(range(len(pairs)))
        random.shuffle(order)
        for i, idx in enumerate(order, 1):
            p = pairs[idx]
            imgs = build_input("C", a.docs, p["doc_uid"], a.cache)["images"]
            msgs = messages_for(p["question"], None, imgs)
            enc_c, n_c = encode(processor, msgs, p["chosen"])
            n_tok = max(1, enc_c["input_ids"].shape[1] - n_c)
            if a.sft_only:
                pc = completion_logprob(model, enc_c, n_c)
                loss = -pc / n_tok
                margin = torch.zeros(())
            else:
                enc_r, n_r = encode(processor, msgs, p["rejected"])
                if "ref_c" in p:  # reference log-probs computed beforehand (scripts/ref_logps.py), e.g. under SFT
                    rc, rr = torch.tensor(p["ref_c"]), torch.tensor(p["ref_r"])
                else:
                    with torch.no_grad(), model.disable_adapter():
                        rc = completion_logprob(model, enc_c, n_c)
                        rr = completion_logprob(model, enc_r, n_r)
                pc = completion_logprob(model, enc_c, n_c)
                pr = completion_logprob(model, enc_r, n_r)
                loss, margin = dpo_loss(pc, pr, rc.to(pc.device), rr.to(pc.device), a.beta)
                if a.sft_weight:
                    loss = loss + a.sft_weight * (-pc / n_tok)
            (loss / a.grad_accum).backward()
            acc_loss += loss.item(); acc_hit += float(margin.item() > 0); acc_margin += margin.item()
            if i % a.grad_accum == 0 or i == len(order):
                for g in opt.param_groups:
                    g["lr"] = cosine_lr(step, total_steps, a.lr, warmup)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                n = a.grad_accum if i % a.grad_accum == 0 else i % a.grad_accum
                row = {"epoch": ep, "step": step, "loss": round(acc_loss / n, 4), "reward_acc": round(acc_hit / n, 3),
                       "margin": round(acc_margin / n, 4), "lr": opt.param_groups[0]["lr"],
                       "elapsed_min": round((time.perf_counter() - t0) / 60, 1)}
                log.append(row)
                print("TRAIN", json.dumps(row), flush=True)
                acc_loss = acc_hit = acc_margin = 0.0
                step += 1
                if a.max_minutes and (time.perf_counter() - t0) / 60 > a.max_minutes:
                    print("time budget reached, saving", flush=True)
                    stop = True
                    break

    a.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out)
    (a.out / "train_log.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()},
                                                      "log": log}, indent=1), encoding="utf-8")
    print("saved", a.out, f"{(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
