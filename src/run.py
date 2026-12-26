"""Run one condition over the sample and append predictions to a JSONL file.

Resumable: question ids already in the output file are skipped.

  python src/run.py --condition C --sample data/sample_300.json \
      --docs data/tat_docs --out runs/qwen7b_C.jsonl --backend hf
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from inputs import CONDITIONS, build_input  # noqa: E402
from models import load_backend  # noqa: E402
from tatdqa import load_sample  # noqa: E402


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["qid"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=CONDITIONS, required=True)
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--docs", type=Path, required=True, help="folder with <uid>.pdf and <uid>.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backend", choices=["hf", "openai", "dry"], default="hf")
    ap.add_argument("--model", default=None)
    ap.add_argument("--ocr", choices=["tesseract", "paddle"], default="tesseract")
    ap.add_argument("--dpi", type=int, default=144)
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--limit", type=int, default=None, help="run only the first N items (smoke test)")
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--quant", choices=["none", "4bit"], default="none")
    ap.add_argument("--max-pixels", type=int, default=1280 * 28 * 28, help="per image, Qwen processor")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder (after DPO)")
    args = ap.parse_args()

    items = load_sample(args.sample)[: args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_ids(args.out)
    kw = {"max_new_tokens": args.max_new_tokens}
    if args.backend == "hf":
        kw.update(dtype=args.dtype, quant=args.quant, max_pixels=args.max_pixels, adapter=args.adapter)
    model = load_backend(args.backend, args.model, **kw)

    with args.out.open("a", encoding="utf-8") as f:
        for n, it in enumerate(items, start=1):
            if it.qid in skip:
                continue
            t0 = time.perf_counter()
            inp = build_input(args.condition, args.docs, it.doc_uid, args.cache,
                              ocr_engine=args.ocr, dpi=args.dpi)
            prep_s = time.perf_counter() - t0  # OCR and rendering time counts toward cost
            try:
                o = model.generate(it.question, inp["text"], inp["images"])
                rec = {"qid": it.qid, "condition": args.condition, "model": model.name,
                       "raw": o.text, "input_tokens": o.input_tokens, "output_tokens": o.output_tokens,
                       "latency_s": round(o.latency_s, 3), "prep_s": round(prep_s, 3),
                       "n_images": len(inp["images"]), "error": None}
            except Exception as e:  # keep going; failures are part of the result
                rec = {"qid": it.qid, "condition": args.condition, "model": getattr(model, "name", "?"),
                       "raw": "", "input_tokens": 0, "output_tokens": 0, "latency_s": 0.0,
                       "prep_s": round(prep_s, 3), "n_images": len(inp["images"]), "error": repr(e)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0:
                print(f"[{args.condition}] {n}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
