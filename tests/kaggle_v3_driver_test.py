"""CPU run of the v3 Kaggle drivers (A then B) on a fake /kaggle/input tree with a tiny random Qwen2.5-VL.

  python tests/kaggle_v3_driver_test.py --model /path/to/tiny_qwen25vl
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
a = ap.parse_args()
tmp = Path(tempfile.mkdtemp())
inp = tmp / "input" / "notebooks" / "chrispark49"
k = inp / "kakao-llm"; (k / "data").mkdir(parents=True); (k / "raw").mkdir()
docs = tmp / "docs"; docs.mkdir()


def make_split(name, uids):
    qa = []
    for d in uids:
        c = canvas.Canvas(str(docs / f"{d}.pdf"), pagesize=A4); c.drawString(72, 750, f"{d} Revenue 22,626"); c.save()
        (docs / f"{d}.json").write_text(json.dumps({"pages": []}))
        qa.append({"doc": {"uid": d, "page": 1, "source": "x"}, "questions": [
            {"uid": f"{d}q{i}", "order": i, "question": "What was revenue?", "answer": ["22,626"],
             "answer_type": "span", "scale": "thousand", "derivation": ""} for i in (1, 2)]})
    (tmp / f"tatdqa_dataset_{name}.json").write_text(json.dumps(qa))
    return qa


dev = make_split("dev", [f"v{i}" for i in range(12)])
make_split("train", [f"t{i}" for i in range(10)])
with zipfile.ZipFile(k / "raw" / "tatdqa_docs_all.zip", "w") as z:
    for f in docs.iterdir():
        z.write(f, f"docs/{f.name}")
# as on Kaggle: QA json files sit next to the zips in raw/, not inside them
for n in ("dev", "train"):
    shutil.copy(tmp / f"tatdqa_dataset_{n}.json", k / "raw" / f"tatdqa_dataset_{n}.json")
test = [{"qid": "v0q1", "doc_uid": "v0", "page": 1, "question": "What was revenue?", "answer": ["22,626"],
         "answer_type": "span", "scale": "thousand", "derivation": ""},
        {"qid": "v1q1", "doc_uid": "v1", "page": 1, "question": "What was revenue?", "answer": ["22,626"],
         "answer_type": "span", "scale": "thousand", "derivation": ""}]
(k / "data" / "sample.json").write_text(json.dumps(test))
# v1 outputs (kakao-vlm-dpo): pool of dev docs v2..v5, fake samples with a right and a wrong answer
o = inp / "kakao-vlm-dpo" / "out"; o.mkdir(parents=True)
pool = [{"qid": f"v{i}q1", "doc_uid": f"v{i}", "page": 1, "question": "What was revenue?", "answer": ["22,626"],
         "answer_type": "span", "scale": "thousand", "derivation": ""} for i in range(2, 6)]
(o / "pool.json").write_text(json.dumps(pool))
right = {"text": 'Step.\n{"answer": "22,626", "scale": "thousand"}', "em": 1.0, "f1": 1.0, "value_ok": 1.0, "parsed": True, "how": "json"}
wrong = {"text": '{"answer": "0", "scale": ""}', "em": 0.0, "f1": 0.0, "value_ok": 0.0, "parsed": True, "how": "json"}
(o / "samples.jsonl").write_text("".join(json.dumps({"qid": p["qid"], "answer_type": "span", "secs": 1.0,
                                                      "samples": [right, wrong]}) + "\n" for p in pool))
tag = Path(a.model).name
(o / f"{tag}-base_C.jsonl").write_text("".join(json.dumps({"qid": t["qid"], "condition": "C", "model": "m", "raw": right["text"] if i else wrong["text"],
                                                           "input_tokens": 1, "output_tokens": 5, "latency_s": 1, "prep_s": 0,
                                                           "n_images": 1, "error": None}) + "\n" for i, t in enumerate(test)))

env = {**os.environ, "SMOKE": "1", "NO_PIP": "1", "MODEL": a.model, "QUANT": "none", "DTYPE": "fp32",
       "MAXPIX": str(16 * 28 * 28), "MAXNEW": "8", "MAXNEW_SAMPLE": "8", "INPUT": str(tmp / "input")}
wa = tmp / "work_a"; shutil.copytree(ROOT, wa, ignore=shutil.ignore_patterns("__pycache__", ".git"))
out_a = tmp / "kaggle_a_out"
r = subprocess.run([sys.executable, "scripts/kaggle_dpo_v3a_driver.py"], cwd=wa, env={**env, "OUT": str(out_a)},
                   capture_output=True, text=True)
print(r.stdout[-2500:]); print(r.stderr[-3000:])
assert r.returncode == 0 and "ALL DONE A" in r.stdout
for f in ("pairs_ref.jsonl", "select.json", "test_sample.json", "sft.jsonl", f"{tag}-base_select.jsonl",
          f"{tag}-sft_select.jsonl", f"{tag}-sft_C.jsonl", "adapter_sft/adapter_config.json"):
    assert (out_a / f).exists(), f
sel = json.loads((out_a / "select.json").read_text())
assert not ({x["doc_uid"] for x in sel} & ({p["doc_uid"] for p in pool} | {"v0", "v1"})), "selection set must be clean"
ptrain = json.loads((out_a / "pool_train.json").read_text())
assert ptrain and all(x["doc_uid"].startswith("t") for x in ptrain)
# part B reads part A's output as an input notebook
shutil.copytree(out_a, inp / "kakao-llm-rescore" / "out3")
wb = tmp / "work_b"; shutil.copytree(ROOT, wb, ignore=shutil.ignore_patterns("__pycache__", ".git"))
r = subprocess.run([sys.executable, "scripts/kaggle_dpo_v3b_driver.py"], cwd=wb, env={**env, "OUT": str(tmp / "kaggle_b_out")},
                   capture_output=True, text=True)
print(r.stdout[-3000:]); print(r.stderr[-3000:])
assert r.returncode == 0 and "ALL DONE B" in r.stdout and "SELECTED" in r.stdout
print("V3 DRIVER TEST PASSED", tmp)
