import glob, json, os, subprocess, sys
runs = sorted(glob.glob("/kaggle/input/**/runs/*_[ABC].jsonl", recursive=True)); sample = glob.glob("/kaggle/input/**/data/sample.json", recursive=True)[0]
print(runs, sample)
for mode in (["--strict"], []):
    out = "res_strict" if mode else "res_lenient"
    subprocess.run([sys.executable, "src/evaluate.py", "--sample", sample, "--runs", *runs, "--outdir", out, *mode], check=True, capture_output=True)
    for s in json.load(open(out + "/summary.json")): print(out, json.dumps({k: s[k] for k in ("condition","EM","F1","parse_rate","EM_strict","recovered","recovered_right","parse_how")}))
for x in map(json.loads, open("res_lenient/recovered.jsonl")): print("REC", json.dumps(x, ensure_ascii=False))
sys.path.insert(0, "src"); from evaluate import parse_pred_lenient
for r in runs:
    for x in map(json.loads, open(r)):
        if not parse_pred_lenient(x["raw"])[2]: print("MISS", x["condition"], x["qid"][:8], repr(x["raw"][-200:]))
