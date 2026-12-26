"""CPU test of the DPO pipeline with a tiny random Qwen2.5-VL model (no GPU, no download).

  python tests/dpo_cpu_test.py --model /path/to/tiny_qwen25vl

Checks: pool excludes test documents, sampling (real generate) and pair building, DPO steps run
and the loss is finite, the adapter saves and loads in the evaluation backend, run.py + evaluate.py work.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
a = ap.parse_args()

tmp = Path(tempfile.mkdtemp())
docs = tmp / "docs"; docs.mkdir()
qa = []
for d in ["d1", "d2", "d3", "d4"]:
    c = canvas.Canvas(str(docs / f"{d}.pdf"), pagesize=A4)
    c.drawString(72, 750, f"{d} Revenue (in thousands) 2019 22,626 2018 20,100")
    c.save()
    (docs / f"{d}.json").write_text(json.dumps({"pages": [{"blocks": [{"order": 1, "text": f"{d} Revenue 22,626"}]}]}))
    qa.append({"doc": {"uid": d, "page": 1, "source": "x"}, "questions": [
        {"uid": f"{d}q1", "order": 1, "question": "What was revenue in 2019?", "answer": ["22,626"],
         "answer_type": "span", "scale": "thousand", "derivation": ""},
        {"uid": f"{d}q2", "order": 2, "question": "What is the change?", "answer": 2526,
         "answer_type": "arithmetic", "scale": "thousand", "derivation": "22626-20100"}]})
(tmp / "qa.json").write_text(json.dumps(qa))
test = [{"qid": "d1q1", "doc_uid": "d1", "page": 1, "question": "What was revenue in 2019?", "answer": ["22,626"],
         "answer_type": "span", "scale": "thousand", "derivation": ""}]
(tmp / "sample.json").write_text(json.dumps(test))


def run(*cmd):
    r = subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-5000:])
        raise SystemExit(f"FAILED: {cmd[0]}")
    return r.stdout


common = ["--docs", docs, "--cache", tmp / "cache"]
print(run("scripts/make_pool.py", "--qa", tmp / "qa.json", "--docs", docs, "--test", tmp / "sample.json",
          "--n", 6, "--out", tmp / "pool.json").strip())
pool = json.loads((tmp / "pool.json").read_text())
assert pool and all(p["doc_uid"] != "d1" for p in pool), "pool must exclude test documents"

# real generation path (tiny model gives nonsense, so no pairs expected from it)
out = run("scripts/sample_pairs.py", "--pool", tmp / "pool.json", *common, "--model", a.model, "--quant", "none",
          "--dtype", "fp32", "--max-pixels", 16 * 28 * 28, "--k", 2, "--max-new-tokens", 8, "--limit", 1,
          "--out", tmp / "samples_real.jsonl", "--pairs", tmp / "pairs_real.jsonl")
print(out.strip().splitlines()[-1])
# pairs from fake answers
out = run("scripts/sample_pairs.py", "--pool", tmp / "pool.json", *common, "--dry", "--k", 2,
          "--out", tmp / "samples.jsonl", "--pairs", tmp / "pairs.jsonl")
stats = json.loads(out.strip().splitlines()[-1].split(" ", 1)[1])
print("pairs:", stats)
assert stats["natural"] > 0 and stats["scale"] > 0
pairs = [json.loads(l) for l in (tmp / "pairs.jsonl").read_text().splitlines()]
sc = [p for p in pairs if p["kind"] == "scale"][0]
assert sc["chosen"] != sc["rejected"] and '"scale"' in sc["rejected"]

# v2: rebuild pairs from the saved samples with the strict chosen rule; a lenient-right answer with an empty
# scale field must not be a chosen answer
lines = (tmp / "samples.jsonl").read_text().splitlines()
r0 = json.loads(lines[0])
r0["samples"].append({"text": 'x {"answer": "22,626 thousand", "scale": ""}', "em": 1.0, "f1": 1.0,
                      "value_ok": 1.0, "parsed": True, "how": "json"})
(tmp / "samples.jsonl").write_text("\n".join([json.dumps(r0)] + lines[1:]) + "\n")
out = run("scripts/sample_pairs.py", "--pool", tmp / "pool.json", *common, "--pairs-only", "--strict-chosen",
          "--out", tmp / "samples.jsonl", "--pairs", tmp / "pairs2.jsonl")
pairs2 = [json.loads(l) for l in (tmp / "pairs2.jsonl").read_text().splitlines()]
assert pairs2 and not any('"scale": ""' in p["chosen"] and "thousand" in p["chosen"] for p in pairs2), "strict chosen"
print("strict pairs:", out.strip().splitlines()[-1])

out = run("scripts/train_dpo.py", "--pairs", tmp / "pairs2.jsonl", *common, "--model", a.model, "--quant", "none",
          "--dtype", "fp32", "--max-pixels", 16 * 28 * 28, "--epochs", 1, "--grad-accum", 2, "--max-pairs", 2,
          "--lr", 1e-3, "--sft-weight", 0.5, "--out", tmp / "adapter2")
assert "TRAIN" in out and (tmp / "adapter2" / "adapter_config.json").exists()

out = run("scripts/train_dpo.py", "--pairs", tmp / "pairs.jsonl", *common, "--model", a.model, "--quant", "none",
          "--dtype", "fp32", "--max-pixels", 16 * 28 * 28, "--epochs", 1, "--grad-accum", 2, "--max-pairs", 4,
          "--lr", 1e-3, "--out", tmp / "adapter")
rows = [json.loads(l.split(" ", 1)[1]) for l in out.splitlines() if l.startswith("TRAIN")]
print("train rows:", rows)
assert rows and all(r["loss"] == r["loss"] for r in rows), "loss must be finite"
assert (tmp / "adapter" / "adapter_config.json").exists()
cfg = json.loads((tmp / "adapter" / "adapter_config.json").read_text())
assert "visual" in cfg["target_modules"], "regex must exclude the vision tower"

run("src/run.py", "--condition", "C", "--sample", tmp / "sample.json", *common, "--out", tmp / "after_C.jsonl",
    "--backend", "hf", "--model", a.model, "--dtype", "fp32", "--max-pixels", 16 * 28 * 28,
    "--max-new-tokens", 8, "--adapter", tmp / "adapter")
rec = json.loads((tmp / "after_C.jsonl").read_text().splitlines()[0])
assert rec["error"] is None, rec["error"]
assert rec["model"].endswith("+adapter")
run("src/evaluate.py", "--sample", tmp / "sample.json", "--runs", tmp / "after_C.jsonl", "--outdir", tmp / "res")

# v3: exclude a previous pool, shard sampling, SFT examples, SFT training, reference log-probs under the SFT
# adapter, DPO that continues the SFT adapter with those stored reference values
print(run("scripts/make_pool.py", "--qa", tmp / "qa.json", "--docs", docs, "--test", tmp / "sample.json",
          "--exclude", tmp / "pool.json", "--n", 6, "--out", tmp / "pool_b.json").strip())
pool_b = json.loads((tmp / "pool_b.json").read_text())
assert not ({p["doc_uid"] for p in pool_b} & ({p["doc_uid"] for p in pool} | {"d1"})), "exclude must drop old docs"
out = run("scripts/sample_pairs.py", "--pool", tmp / "pool.json", *common, "--dry", "--k", 2, "--shard", "1/2",
          "--out", tmp / "samples_s1.jsonl", "--pairs", tmp / "pairs_s1.jsonl")
n_s1 = len((tmp / "samples_s1.jsonl").read_text().splitlines())
assert n_s1 == len(pool[1::2]), (n_s1, len(pool))
out = run("scripts/sample_pairs.py", "--pool", tmp / "pool.json", *common, "--pairs-only", "--strict-chosen",
          "--out", tmp / "samples.jsonl", "--pairs", tmp / "pairs3.jsonl", "--sft-out", tmp / "sft.jsonl")
st3 = json.loads(out.strip().splitlines()[-1].split(" ", 1)[1])
sft = [json.loads(l) for l in (tmp / "sft.jsonl").read_text().splitlines()]
assert sft and st3["sft"] == len(sft) and all(x["kind"] == "sft" for x in sft)
assert not any('"scale": ""' in x["chosen"] and "thousand" in x["chosen"] for x in sft), "SFT uses the strict rule"
out = run("scripts/train_dpo.py", "--pairs", tmp / "sft.jsonl", *common, "--model", a.model, "--quant", "none",
          "--dtype", "fp32", "--max-pixels", 16 * 28 * 28, "--epochs", 1, "--grad-accum", 2, "--lr", 1e-3,
          "--sft-only", "--out", tmp / "adapter_sft")
assert "TRAIN" in out and (tmp / "adapter_sft" / "adapter_config.json").exists()
out = run("scripts/ref_logps.py", "--pairs", tmp / "pairs3.jsonl", "--adapter", tmp / "adapter_sft", *common,
          "--model", a.model, "--quant", "none", "--dtype", "fp32", "--max-pixels", 16 * 28 * 28, "--max-pairs", 2,
          "--out", tmp / "pairs3_ref.jsonl")
ref = [json.loads(l) for l in (tmp / "pairs3_ref.jsonl").read_text().splitlines()]
assert len(ref) == 2 and all(isinstance(p["ref_c"], float) and p["ref_c"] < 0 for p in ref)
out = run("scripts/train_dpo.py", "--pairs", tmp / "pairs3_ref.jsonl", *common, "--model", a.model, "--quant", "none",
          "--dtype", "fp32", "--max-pixels", 16 * 28 * 28, "--epochs", 1, "--grad-accum", 2, "--lr", 1e-3,
          "--sft-weight", 0.5, "--init-adapter", tmp / "adapter_sft", "--out", tmp / "adapter_dpo3")
rows3 = [json.loads(l.split(" ", 1)[1]) for l in out.splitlines() if l.startswith("TRAIN")]
assert "precomputed ref: 2" in out and rows3 and rows3[0]["loss"] == rows3[0]["loss"]
run("src/run.py", "--condition", "C", "--sample", tmp / "sample.json", *common, "--out", tmp / "after3_C.jsonl",
    "--backend", "hf", "--model", a.model, "--dtype", "fp32", "--max-pixels", 16 * 28 * 28,
    "--max-new-tokens", 8, "--adapter", tmp / "adapter_dpo3")
assert json.loads((tmp / "after3_C.jsonl").read_text().splitlines()[0])["error"] is None
print("v3 steps ok:", st3, rows3)
print("DPO CPU TEST PASSED", tmp)
