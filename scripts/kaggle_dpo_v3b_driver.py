"""Stage 3 v3, part B on Kaggle: DPO on top of the SFT adapter (reference = SFT, stored log-probs), evaluation.

Input: the part A output (out3/: pairs_ref.jsonl, adapter_sft/, select.json, test_sample.json, base and SFT runs)
and Kakao_LLM output (TAT-DQA files). Settings: GPU T4 x2, Internet on.
Selection rule (fixed before any v3 result): SFT or SFT+DPO, whichever has the higher EM on the 60-question dev
selection set (ties go to SFT, the simpler model), is the headline; all test numbers are printed either way.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

SMOKE = os.environ.get("SMOKE", "0") == "1"
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
QUANT = os.environ.get("QUANT", "4bit")
DTYPE = ["--dtype", os.environ["DTYPE"]] if os.environ.get("DTYPE") else []
MAXPIX = int(os.environ.get("MAXPIX", 1024 * 28 * 28))
OUT = os.environ.get("OUT", "/kaggle/working/out3b")
INPUT = os.environ.get("INPUT", "/kaggle/input")
W = os.path.abspath(".")
os.makedirs(OUT, exist_ok=True)
P = dict(train_min=3, lr=1e-5, sft=0.5, test_limit=3) if SMOKE else dict(train_min=330, lr=1e-5, sft=0.5, test_limit=None)
print("V3B", "SMOKE" if SMOKE else "FULL", P, flush=True)
T0 = time.time()
LOCK = threading.Lock()


def sh(cmd, env=None):
    with LOCK:
        print("$", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run(list(map(str, cmd)), env={**os.environ, **(env or {})}, capture_output=True, text=True)
    with LOCK:
        print(r.stdout[-5000:], flush=True)
        if r.returncode != 0:
            print(r.stderr[-6000:], flush=True)
    if r.returncode != 0:
        raise SystemExit(f"step failed: {cmd[1]}")
    return r.stdout


def find(pattern, want=None):
    hits = sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True), key=lambda p: (want or "") not in p)
    print("FOUND", pattern, hits[:3], flush=True)
    return hits[0]


if not os.environ.get("NO_PIP"):
    sh([sys.executable, "-m", "pip", "-q", "install", "transformers>=4.57", "accelerate", "peft", "bitsandbytes",
        "qwen-vl-utils", "pymupdf", "reportlab"])
inp = find("data/sample.json", "kakao-llm/")
src_root = os.path.dirname(os.path.dirname(inp))
sh([sys.executable, "scripts/prepare_data.py", "--src", src_root, "--out", f"{W}/data", "--split", "dev"])
DOCS = f"{W}/data/tat_docs"
tag = MODEL.split("/")[-1]
a_out = os.path.dirname(find("out3/pairs_ref.jsonl", "kakao-llm-rescore"))
for name in ("pairs_ref.jsonl", "select.json", "test_sample.json", "pairs_all.jsonl", "sft.jsonl",
             f"{tag}-base_C.jsonl", f"{tag}-base_select.jsonl", f"{tag}-sft_select.jsonl", f"{tag}-sft_C.jsonl"):
    shutil.copy(f"{a_out}/{name}", f"{OUT}/{name}")
shutil.copytree(f"{a_out}/adapter_sft", f"{OUT}/adapter_sft", dirs_exist_ok=True)
TEST = f"{OUT}/test_sample.json"

common = ["--docs", DOCS, "--cache", f"{W}/cache", "--max-pixels", MAXPIX]
mq = ["--model", MODEL, "--quant", QUANT, *DTYPE]
sh([sys.executable, "scripts/train_dpo.py", "--pairs", f"{OUT}/pairs_ref.jsonl", *common, *mq, "--epochs", 1,
    "--init-adapter", f"{OUT}/adapter_sft", "--lr", P["lr"], "--sft-weight", P["sft"], "--max-minutes", P["train_min"],
    "--out", f"{OUT}/adapter_dpo3"], env={"CUDA_VISIBLE_DEVICES": "0"})
print(f"training done at {(time.time() - T0) / 60:.0f} min", flush=True)

evalc = [sys.executable, "src/run.py", "--condition", "C", *common, "--backend", "hf", *mq,
         "--max-new-tokens", int(os.environ.get("MAXNEW", 512)), "--adapter", f"{OUT}/adapter_dpo3"]
lim = ["--limit", P["test_limit"]] if P["test_limit"] else []
errs = []


def ev(args, gpu):
    try:
        sh(evalc + args, env={"CUDA_VISIBLE_DEVICES": gpu})
    except BaseException as e:
        errs.append(e)


ts = [threading.Thread(target=ev, args=(["--sample", TEST, *lim, "--out", f"{OUT}/{tag}-dpo3_C.jsonl"], "0")),
      threading.Thread(target=ev, args=(["--sample", f"{OUT}/select.json", "--out", f"{OUT}/{tag}-dpo3_select.jsonl"], "1"))]
[t.start() for t in ts]
[t.join() for t in ts]
if errs:
    raise SystemExit(f"evaluation failed: {errs[0]}")

em = {}
for name, smp in (("base_C", TEST), ("sft_C", TEST), ("dpo3_C", TEST), ("base_select", f"{OUT}/select.json"),
                  ("sft_select", f"{OUT}/select.json"), ("dpo3_select", f"{OUT}/select.json")):
    sh([sys.executable, "src/evaluate.py", "--sample", smp, "--runs", f"{OUT}/{tag}-{name}.jsonl", "--outdir", f"{OUT}/res_{name}"])
    for s in json.load(open(f"{OUT}/res_{name}/summary.json")):
        em[name] = s.get("EM")
        print("SUMMARY", name, json.dumps({k: s.get(k) for k in ("n", "EM", "F1", "parse_rate", "avg_secs", "avg_out_tokens")}
                                          | {k: v for k, v in s.items() if k.startswith("EM_") and k != "EM_strict"}), flush=True)
for b, d in (("base", "sft"), ("base", "dpo3"), ("sft", "dpo3")):
    print("PAIR", b, "->", d, flush=True)
    sh([sys.executable, "scripts/compare_dpo.py", "--sample", TEST, "--base", f"{OUT}/{tag}-{b}_C.jsonl",
        "--dpo", f"{OUT}/{tag}-{d}_C.jsonl"] + (["--train-log", f"{OUT}/adapter_dpo3/train_log.json"] if d == "dpo3" else []))
pick = "dpo3" if (em.get("dpo3_select") or 0) > (em.get("sft_select") or 0) else "sft"
print("SELECTED", json.dumps({"by_select_EM": {k: em.get(f"{k}_select") for k in ("base", "sft", "dpo3")},
                              "pick": pick, "test_EM": {k: em.get(f"{k}_C") for k in ("base", "sft", "dpo3")}}), flush=True)
shutil.rmtree(f"{W}/data/extracted", ignore_errors=True)
shutil.rmtree(f"{W}/cache", ignore_errors=True)
print(f"ALL DONE B {(time.time() - T0) / 60:.0f} min", flush=True)
