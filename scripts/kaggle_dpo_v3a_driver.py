"""Stage 3 v3, part A on Kaggle: more on-policy samples, SFT on the model's own correct answers, SFT reference.

Plan fixed before running (Dec 27). v1 (DPO, 281 pairs) lowered test EM .347->.213, v2 (strict pairs + NLL term,
250 pairs) .347->.307. v3 = rejection-sampling SFT first, then DPO on top with the SFT model as reference, about
twice the pairs (new questions from the TAT-DQA train split; their documents are not in the test sample).
  A (this file): train-split pool, sampling on both GPUs, strict pairs + SFT examples, SFT training,
                 reference log-probs under the SFT adapter, base/SFT on a 60-question dev selection set and SFT on test.
  B (kaggle_dpo_v3b_driver.py): DPO from the SFT adapter, evaluation, comparison.
Selection rule (decided before any v3 result): the checkpoint (SFT or SFT+DPO) with the higher EM on the selection
set is the headline; test results for both are reported either way.

Inputs: Kakao_LLM output (TAT-DQA files + data/sample.json) and kakao-vlm-dpo output (v1 samples, pool, baseline).
Settings: GPU T4 x2, Internet on.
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
OUT = os.environ.get("OUT", "/kaggle/working/out3")
INPUT = os.environ.get("INPUT", "/kaggle/input")
W = os.path.abspath(".")
os.makedirs(OUT, exist_ok=True)
P = dict(train_pool=6, k=2, sample_min=4, sft_min=3, sft_lr=1e-4, ref_pairs=4, select_n=3, test_limit=3) if SMOKE else \
    dict(train_pool=900, k=4, sample_min=230, sft_min=120, sft_lr=1e-4, ref_pairs=500, select_n=60, test_limit=None)
print("V3A", "SMOKE" if SMOKE else "FULL", P, flush=True)
T0 = time.time()
LOCK = threading.Lock()


def sh(cmd, env=None, log=None):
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


def parallel(*jobs):
    """Run each job (a list of callables) in its own thread; re-raise the first failure."""
    errs = []

    def run(seq):
        try:
            for f in seq:
                f()
        except BaseException as e:  # SystemExit from sh
            errs.append(e)
    ts = [threading.Thread(target=run, args=(j,)) for j in jobs]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if errs:
        raise SystemExit(f"parallel step failed: {errs[0]}")


if not os.environ.get("NO_PIP"):
    sh([sys.executable, "-m", "pip", "-q", "install", "transformers>=4.57", "accelerate", "peft", "bitsandbytes",
        "qwen-vl-utils", "pymupdf", "reportlab"])
inp = find("data/sample.json", "kakao-llm")
src_root = os.path.dirname(os.path.dirname(inp))
shutil.copy(inp, "data_sample.json")
sh([sys.executable, "scripts/prepare_data.py", "--src", src_root, "--out", f"{W}/data", "--split", "dev"])
# documents are already extracted under data/extracted; the QA json files sit outside the zips,
# so link them into a small folder instead of unzipping every document a second time
qa_dir = f"{W}/qa_src"
os.makedirs(qa_dir, exist_ok=True)
for q in glob.glob(f"{src_root}/**/*.json", recursive=True) + glob.glob(f"{W}/data/extracted/**/tatdqa_dataset_*.json", recursive=True):
    if os.path.basename(q).startswith("tatdqa_dataset_"):
        dst = os.path.join(qa_dir, os.path.basename(q))
        if not os.path.exists(dst):
            os.symlink(os.path.realpath(q), dst)
print("QA links:", sorted(os.listdir(qa_dir)), flush=True)
sh([sys.executable, "scripts/prepare_data.py", "--src", f"{W}/data/extracted", qa_dir, "--out", f"{W}/data_train", "--split", "train"])
DOCS = f"{W}/data/tat_docs"
tag = MODEL.split("/")[-1]
for name in ("samples.jsonl", "pool.json", f"{tag}-base_C.jsonl"):
    shutil.copy(find(f"out/{name}", "kakao-vlm-dpo"), f"{OUT}/{name}")
shutil.copy("data_sample.json", f"{OUT}/test_sample.json")

sh([sys.executable, "scripts/make_pool.py", "--qa", f"{W}/data_train/qa.json", "--docs", DOCS, "--test", "data_sample.json",
    "--exclude", f"{OUT}/pool.json", "--n", P["train_pool"], "--seed", 11, "--out", f"{OUT}/pool_train.json"])
sh([sys.executable, "scripts/make_pool.py", "--qa", f"{W}/data/qa.json", "--docs", DOCS, "--test", "data_sample.json",
    "--exclude", f"{OUT}/pool.json", f"{OUT}/pool_train.json", "--n", P["select_n"], "--seed", 23,
    "--out", f"{OUT}/select.json"])

common = ["--docs", DOCS, "--cache", f"{W}/cache", "--max-pixels", MAXPIX]
mq = ["--model", MODEL, "--quant", QUANT, *DTYPE]


def sample(shard):
    return lambda: sh([sys.executable, "scripts/sample_pairs.py", "--pool", f"{OUT}/pool_train.json", *common, *mq,
                       "--k", P["k"], "--max-minutes", P["sample_min"],
                       "--max-new-tokens", int(os.environ.get("MAXNEW_SAMPLE", 384)), "--shard", f"{shard}/2",
                       "--out", f"{OUT}/samples_train_{shard}.jsonl", "--pairs", f"{W}/pairs_tmp_{shard}.jsonl"],
                      env={"CUDA_VISIBLE_DEVICES": str(shard)})


parallel([sample(0)], [sample(1)])
print(f"sampling done at {(time.time() - T0) / 60:.0f} min", flush=True)

pool_all = json.load(open(f"{OUT}/pool.json")) + json.load(open(f"{OUT}/pool_train.json"))
json.dump(pool_all, open(f"{OUT}/pool_all.json", "w"))
with open(f"{OUT}/samples_all.jsonl", "w") as f:
    for name in ("samples.jsonl", "samples_train_0.jsonl", "samples_train_1.jsonl"):
        f.write(open(f"{OUT}/{name}").read())
sh([sys.executable, "scripts/sample_pairs.py", "--pool", f"{OUT}/pool_all.json", *common, "--pairs-only", "--strict-chosen",
    "--out", f"{OUT}/samples_all.jsonl", "--pairs", f"{OUT}/pairs_all.jsonl", "--sft-out", f"{OUT}/sft.jsonl"])

evalc = [sys.executable, "src/run.py", "--condition", "C", *common, "--backend", "hf", *mq,
         "--max-new-tokens", int(os.environ.get("MAXNEW", 512))]
lim = ["--limit", P["test_limit"]] if P["test_limit"] else []
sft_done = threading.Event()


def train_sft():
    sh([sys.executable, "scripts/train_dpo.py", "--pairs", f"{OUT}/sft.jsonl", *common, *mq, "--sft-only", "--epochs", 1,
        "--lr", P["sft_lr"], "--max-minutes", P["sft_min"], "--out", f"{OUT}/adapter_sft"], env={"CUDA_VISIBLE_DEVICES": "0"})
    sft_done.set()


def ref():
    sh([sys.executable, "scripts/ref_logps.py", "--pairs", f"{OUT}/pairs_all.jsonl", "--adapter", f"{OUT}/adapter_sft",
        *common, *mq, "--max-pairs", P["ref_pairs"], "--out", f"{OUT}/pairs_ref.jsonl"], env={"CUDA_VISIBLE_DEVICES": "0"})


def wait_sft():
    sft_done.wait()


g1 = {"CUDA_VISIBLE_DEVICES": "1"}
try:
    parallel([train_sft, ref],
             [lambda: sh(evalc + ["--sample", f"{OUT}/select.json", "--out", f"{OUT}/{tag}-base_select.jsonl"], env=g1),
              wait_sft,
              lambda: sh(evalc + ["--sample", f"{OUT}/select.json", "--out", f"{OUT}/{tag}-sft_select.jsonl",
                                  "--adapter", f"{OUT}/adapter_sft"], env=g1),
              lambda: sh(evalc + ["--sample", "data_sample.json", *lim, "--out", f"{OUT}/{tag}-sft_C.jsonl",
                                  "--adapter", f"{OUT}/adapter_sft"], env=g1)])
finally:
    sft_done.set()

for name, smp in (("base_select", f"{OUT}/select.json"), ("sft_select", f"{OUT}/select.json"), ("sft_C", "data_sample.json")):
    sh([sys.executable, "src/evaluate.py", "--sample", smp, "--runs", f"{OUT}/{tag}-{name}.jsonl", "--outdir", f"{OUT}/res_{name}"])
    for s in json.load(open(f"{OUT}/res_{name}/summary.json")):
        print("SUMMARY", name, json.dumps({k: s.get(k) for k in ("n", "EM", "F1", "parse_rate", "avg_secs", "avg_out_tokens")}), flush=True)
sh([sys.executable, "scripts/compare_dpo.py", "--sample", "data_sample.json", "--base", f"{OUT}/{tag}-base_C.jsonl",
    "--dpo", f"{OUT}/{tag}-sft_C.jsonl", "--train-log", f"{OUT}/adapter_sft/train_log.json"])
shutil.rmtree(f"{W}/data/extracted", ignore_errors=True)
shutil.rmtree(f"{W}/cache", ignore_errors=True)
print(f"ALL DONE A {(time.time() - T0) / 60:.0f} min", flush=True)
