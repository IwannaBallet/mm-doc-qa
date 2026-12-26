"""Stage 3 v2 on Kaggle: reuse v1's sampled answers and baseline, rebuild stricter pairs, retrain, evaluate.

Why v2: v1 (281 pairs) lowered EM from .347 to .213. Two causes in the v1 data and loss:
  1. Chosen answers were picked by the lenient scorer, so some had the unit inside the answer text and an empty
     "scale" field. Their scale pairs then had a filled "scale" field as the rejected side, which taught the model to
     leave "scale" empty (74 of 83 test answers with a gold scale came back empty after DPO, 16 before).
  2. Plain DPO also cut the reasoning: 93 of 150 answers became bare JSON (21 before) and arithmetic EM fell .297->.125.
Fixes: --strict-chosen (chosen must carry the gold scale in its field), --sft-weight (RPO-style NLL on chosen),
lower learning rate.

Inputs: Kakao_LLM output (TAT-DQA dev + data/sample.json) and kakao-vlm-dpo output (v1: out/samples.jsonl,
out/pool.json, out/*-base_C.jsonl). Settings: GPU T4 x2, Internet on.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

SMOKE = os.environ.get("SMOKE", "0") == "1"
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
QUANT = os.environ.get("QUANT", "4bit")
MAXPIX = int(os.environ.get("MAXPIX", 1024 * 28 * 28))
OUT = os.environ.get("OUT", "/kaggle/working/out2")
INPUT = os.environ.get("INPUT", "/kaggle/input")
W = os.path.abspath(".")
os.makedirs(OUT, exist_ok=True)
P = dict(test_limit=5, train_pairs=8, train_min=10, lr=1e-5, sft=0.5) if SMOKE else \
    dict(test_limit=None, train_pairs=360, train_min=270, lr=1e-5, sft=0.5)
print("V2", "SMOKE" if SMOKE else "FULL", P, flush=True)
T0 = time.time()


def sh(cmd, env=None):
    print("$", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run(list(map(str, cmd)), env={**os.environ, **(env or {})}, capture_output=True, text=True)
    print(r.stdout[-6000:], flush=True)
    if r.returncode != 0:
        print(r.stderr[-6000:], flush=True)
        raise SystemExit(f"step failed: {cmd[1]}")
    return r.stdout


def find(pattern, want=None):
    hits = sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True), key=lambda p: (want or "") not in p)
    print("FOUND", pattern, hits[:3], flush=True)
    return hits[0]


sh([sys.executable, "-m", "pip", "-q", "install", "transformers>=4.57", "accelerate", "peft", "bitsandbytes",
    "qwen-vl-utils", "pymupdf", "reportlab"])
inp = find("data/sample.json", "kakao-llm")
src_root = os.path.dirname(os.path.dirname(inp))
shutil.copy(inp, "data_sample.json")
sh([sys.executable, "scripts/prepare_data.py", "--src", src_root, f"{W}/raw", "--out", f"{W}/data", "--split", "dev"])
DOCS = f"{W}/data/tat_docs"
for name in ("samples.jsonl", "pool.json"):
    shutil.copy(find(f"out/{name}", "kakao-vlm-dpo"), f"{OUT}/{name}")
tag = MODEL.split("/")[-1]
shutil.copy(find(f"out/{tag}-base_C.jsonl", "kakao-vlm-dpo"), f"{OUT}/{tag}-base_C.jsonl")

common = ["--docs", DOCS, "--cache", f"{W}/cache", "--max-pixels", MAXPIX]
sh([sys.executable, "scripts/sample_pairs.py", "--pool", f"{OUT}/pool.json", *common, "--pairs-only", "--strict-chosen",
    "--out", f"{OUT}/samples.jsonl", "--pairs", f"{OUT}/pairs.jsonl"])
n_pairs = sum(1 for l in open(f"{OUT}/pairs.jsonl") if l.strip())
epochs = 2 if n_pairs <= 180 else 1
print(f"pairs {n_pairs} -> epochs {epochs}", flush=True)
tr = [sys.executable, "scripts/train_dpo.py", "--pairs", f"{OUT}/pairs.jsonl", *common, "--model", MODEL, "--quant", QUANT,
      "--epochs", epochs, "--max-minutes", P["train_min"], "--lr", P["lr"], "--sft-weight", P["sft"],
      "--max-pairs", P["train_pairs"], "--out", f"{OUT}/adapter_dpo2"]
sh(tr, env={"CUDA_VISIBLE_DEVICES": "0"})
print(f"training done at {(time.time() - T0) / 60:.0f} min", flush=True)

evalc = [sys.executable, "src/run.py", "--condition", "C", "--sample", "data_sample.json", *common,
         "--backend", "hf", "--model", MODEL, "--quant", QUANT, "--max-new-tokens", int(os.environ.get("MAXNEW", 512))]
if P["test_limit"]:
    evalc += ["--limit", P["test_limit"]]
sh(evalc + ["--out", f"{OUT}/{tag}-dpo2_C.jsonl", "--adapter", f"{OUT}/adapter_dpo2"], env={"CUDA_VISIBLE_DEVICES": "0"})

for name in ("base", "dpo2"):
    sh([sys.executable, "src/evaluate.py", "--sample", "data_sample.json", "--runs", f"{OUT}/{tag}-{name}_C.jsonl",
        "--outdir", f"{OUT}/res_{name}"])
    for s in json.load(open(f"{OUT}/res_{name}/summary.json")):
        print("SUMMARY", name, json.dumps({k: s.get(k) for k in ("EM", "F1", "parse_rate", "EM_strict", "avg_secs",
                                                                  "avg_in_tokens", "avg_out_tokens")}), flush=True)
sh([sys.executable, "scripts/compare_dpo.py", "--sample", "data_sample.json", "--base", f"{OUT}/{tag}-base_C.jsonl",
    "--dpo", f"{OUT}/{tag}-dpo2_C.jsonl", "--train-log", f"{OUT}/adapter_dpo2/train_log.json"])
shutil.rmtree(f"{W}/data/extracted", ignore_errors=True)
shutil.rmtree(f"{W}/raw", ignore_errors=True)
print(f"ALL DONE {(time.time() - T0) / 60:.0f} min", flush=True)
