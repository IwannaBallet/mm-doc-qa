"""Stage 3 (small) on Kaggle: baseline -> preference pairs -> LoRA DPO -> evaluation.

Input: the Kakao_LLM notebook's output (stage 1), which holds the TAT-DQA dev files and data/sample.json.
Settings: GPU T4 x2, Internet on. SMOKE=1 runs a few items of every step first.
GPU 1 runs the baseline evaluation while GPU 0 samples answers for the pairs.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

SMOKE = os.environ.get("SMOKE", "1") == "1"
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
QUANT = os.environ.get("QUANT", "4bit")
MAXPIX = int(os.environ.get("MAXPIX", 1024 * 28 * 28))
OUT = os.environ.get("OUT", "/kaggle/working/out")
INPUT = os.environ.get("INPUT", "/kaggle/input")
W = os.path.abspath(".")
os.makedirs(OUT, exist_ok=True)
P = dict(pool=12, k=2, test_limit=5, train_pairs=8, epochs=1, sample_min=20, train_min=15) if SMOKE else \
    dict(pool=400, k=4, test_limit=None, train_pairs=360, epochs=None, sample_min=200, train_min=240)
print("SMOKE" if SMOKE else "FULL", P, flush=True)
T0 = time.time()


def sh(cmd, env=None, bg=False):
    print("$", " ".join(map(str, cmd)), flush=True)
    e = {**os.environ, **(env or {})}
    if bg:
        return subprocess.Popen(list(map(str, cmd)), env=e, stdout=open(f"{OUT}/baseline.log", "w"), stderr=subprocess.STDOUT)
    r = subprocess.run(list(map(str, cmd)), env=e, capture_output=True, text=True)
    print(r.stdout[-6000:], flush=True)
    if r.returncode != 0:
        print(r.stderr[-6000:], flush=True)
        raise SystemExit(f"step failed: {cmd[1]}")
    return r.stdout


sh([sys.executable, "-m", "pip", "-q", "install", "transformers>=4.57", "accelerate", "peft", "bitsandbytes",
    "qwen-vl-utils", "pymupdf", "reportlab"])
inp = sorted(glob.glob(f"{INPUT}/**/data/sample.json", recursive=True))[0]
src_root = os.path.dirname(os.path.dirname(inp))
shutil.copy(inp, "data_sample.json")
print("input root:", src_root, "top:", sorted(os.listdir(src_root))[:20], flush=True)
DRIVE_FOLDER = "https://drive.google.com/drive/folders/1SGpZyRWqycMd_dZim1ygvWhl5KdJYDR2"
prep = [sys.executable, "scripts/prepare_data.py", "--src", src_root, f"{W}/raw", "--out", f"{W}/data", "--split", "dev"]
try:
    sh(prep)
except SystemExit as e:
    print("prepare_data failed on the input alone:", e, "- downloading the official dev files", flush=True)
    sh([sys.executable, "-m", "pip", "-q", "install", "gdown"])
    subprocess.run(["gdown", "--folder", DRIVE_FOLDER, "-O", f"{W}/raw", "--remaining-ok"])
    sh(prep)
DOCS = f"{W}/data/tat_docs"
sh([sys.executable, "scripts/make_pool.py", "--qa", f"{W}/data/qa.json", "--docs", DOCS, "--test", "data_sample.json",
    "--n", P["pool"], "--out", f"{OUT}/pool.json"])

tag = MODEL.split("/")[-1]
common = ["--docs", DOCS, "--cache", f"{W}/cache", "--max-pixels", MAXPIX]
evalc = [sys.executable, "src/run.py", "--condition", "C", "--sample", "data_sample.json", *common,
         "--backend", "hf", "--model", MODEL, "--quant", QUANT, "--max-new-tokens", int(os.environ.get("MAXNEW", 512))]
if P["test_limit"]:
    evalc += ["--limit", P["test_limit"]]
base = sh(evalc + ["--out", f"{OUT}/{tag}-base_C.jsonl"], env={"CUDA_VISIBLE_DEVICES": "1"}, bg=True)
sh([sys.executable, "scripts/sample_pairs.py", "--pool", f"{OUT}/pool.json", *common, "--model", MODEL, "--quant", QUANT,
    "--max-new-tokens", int(os.environ.get("MAXNEW_SAMPLE", 384)),
    "--k", P["k"], "--max-minutes", P["sample_min"], "--out", f"{OUT}/samples.jsonl", "--pairs", f"{OUT}/pairs.jsonl"],
   env={"CUDA_VISIBLE_DEVICES": "0"})
print(f"sampling done at {(time.time() - T0) / 60:.0f} min", flush=True)

n_pairs = sum(1 for l in open(f"{OUT}/pairs.jsonl") if l.strip())
# about 40 s per pair on one T4 (4-bit, fp32 compute): two passes over a small set, one over a large one
epochs = P["epochs"] or (2 if n_pairs <= 180 else 1)
print(f"pairs {n_pairs} -> epochs {epochs}", flush=True)
tr = [sys.executable, "scripts/train_dpo.py", "--pairs", f"{OUT}/pairs.jsonl", *common, "--model", MODEL, "--quant", QUANT,
      "--epochs", epochs, "--max-minutes", P["train_min"], "--out", f"{OUT}/adapter_dpo"]
if P["train_pairs"]:
    tr += ["--max-pairs", P["train_pairs"]]
sh(tr, env={"CUDA_VISIBLE_DEVICES": "0"})
print(f"training done at {(time.time() - T0) / 60:.0f} min", flush=True)

base.wait()
print(open(f"{OUT}/baseline.log").read()[-3000:], flush=True)
sh(evalc + ["--out", f"{OUT}/{tag}-dpo_C.jsonl", "--adapter", f"{OUT}/adapter_dpo"], env={"CUDA_VISIBLE_DEVICES": "0"})

for name in ("base", "dpo"):
    sh([sys.executable, "src/evaluate.py", "--sample", "data_sample.json", "--runs", f"{OUT}/{tag}-{name}_C.jsonl",
        "--outdir", f"{OUT}/res_{name}"])
    for s in json.load(open(f"{OUT}/res_{name}/summary.json")):
        print("SUMMARY", name, json.dumps({k: s.get(k) for k in ("EM", "F1", "parse_rate", "EM_strict", "avg_secs",
                                                                  "avg_in_tokens", "avg_out_tokens")}), flush=True)
        print("BYTYPE", name, json.dumps({k: v for k, v in s.items() if k.startswith("EM_") and k != "EM_strict"}), flush=True)
sh([sys.executable, "scripts/compare_dpo.py", "--sample", "data_sample.json", "--base", f"{OUT}/{tag}-base_C.jsonl",
    "--dpo", f"{OUT}/{tag}-dpo_C.jsonl", "--train-log", f"{OUT}/adapter_dpo/train_log.json"])
shutil.rmtree(f"{W}/data/extracted", ignore_errors=True)  # 2 GB of unzipped input; keep the saved output small
print(f"ALL DONE {(time.time() - T0) / 60:.0f} min", flush=True)
