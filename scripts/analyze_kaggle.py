"""Rescore the saved 150-question runs and print an error analysis (runs on Kaggle CPU).

Reads the Kakao_LLM notebook output attached as input: runs/*.jsonl, data/sample.json,
raw/tatdqa_docs_dev.zip (dataset text, condition A) and cache/*_tesseract_144.txt (OCR, B).
"""
import glob, json, os, re, subprocess, sys, zipfile
from collections import Counter
sys.path.insert(0, "src")
from evaluate import parse_pred, parse_pred_lenient, score, _unwrap  # noqa: E402
from tatdqa import load_sample  # noqa: E402

root = os.environ.get("MMQA_ROOT") or os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/data/sample.json", recursive=True)[0]))
runs = sorted(glob.glob(f"{root}/runs/*_[ABC].jsonl")); sample = f"{root}/data/sample.json"
for out, mode, tol in (("res_strict", ["--strict"], "0"), ("res_lenient", [], "0"), ("res_lenient_tol1pct", [], "0.01")):
    subprocess.run([sys.executable, "src/evaluate.py", "--sample", sample, "--runs", *runs, "--outdir", out, *mode], check=True, capture_output=True, env={**os.environ, "MMQA_REL_TOL": tol})
    for s in json.load(open(out + "/summary.json")):
        print("SUMMARY", out, json.dumps({k: s[k] for k in ("condition", "EM", "F1", "parse_rate", "EM_strict", "F1_strict", "recovered", "recovered_right", "avg_in_tokens", "avg_out_tokens", "avg_secs")}))
        print("BYTYPE", out, s["condition"], json.dumps({k: v for k, v in s.items() if k.startswith("EM_") and k != "EM_strict"}))

gold = {it.qid: it for it in load_sample(sample)}
recs = {}
for r in runs:
    for x in map(json.loads, open(r)):
        recs.setdefault(x["qid"], {})[x["condition"]] = x
zf = zipfile.ZipFile(glob.glob(f"{root}/raw/tatdqa_docs_dev.zip")[0])
names = {os.path.basename(n): n for n in zf.namelist()}

def doc_text(uid):
    n = names.get(f"{uid}.json")
    if not n: return ""
    d = json.loads(zf.read(n))
    pages = d.get("pages", d if isinstance(d, list) else [])
    return " ".join(b.get("text", "") for p in pages for b in p.get("blocks", []))

def ocr_text(uid):
    f = glob.glob(f"{root}/cache/{uid}_tesseract_*.txt")
    return open(f[0], encoding="utf-8").read() if f else ""

def squash(s): return re.sub(r"[\s,$()]", "", str(s).lower())

def present(g, text):
    vals = g if isinstance(g, list) else [g]
    t = squash(text)
    return all(squash(v) in t for v in vals if str(v).strip())

pattern = Counter(); hint = Counter(); rows = []
lat = {c: Counter() for c in "ABC"}
for qid, it in gold.items():
    res = {}
    for c in "ABC":
        x = recs.get(qid, {}).get(c)
        if not x: continue
        ans, sc, ok, how = parse_pred_lenient(x["raw"])
        s = score(it.answer, it.scale, ans, sc) if ok else {"em": 0.0, "f1": 0.0, "value_ok": 0.0, "scale_ok": 0.0}
        res[c] = {"pred": ans, "sc": sc, "em": int(s["em"]), "val": int(s["value_ok"]), "scok": int(s["scale_ok"]), "how": how or "none"}
        lat[c].update({"n": 1, "secs": x["latency_s"], "prep": x["prep_s"], "in": x["input_tokens"], "out": x["output_tokens"]})
    key = "".join(c if res.get(c, {}).get("em") else "-" for c in "ABC")
    pattern[key] += 1
    for c, v in res.items():
        if not v["em"]:
            if v["how"] == "none": hint[(c, "unparsed")] += 1
            elif v["val"] and not v["scok"]: hint[(c, "scale_only")] += 1
            else: hint[(c, "wrong_value")] += 1
    if key in ("ABC", "---"): continue
    a_has = present(_unwrap(it.answer), doc_text(it.doc_uid)) if it.answer_type in ("span", "multi-span") else None
    b_has = present(_unwrap(it.answer), ocr_text(it.doc_uid)) if it.answer_type in ("span", "multi-span") else None
    rows.append({"q": qid[:8], "type": it.answer_type, "key": key, "question": it.question[:110], "gold": it.answer, "gs": it.scale,
                 "A": [res["A"]["pred"], res["A"]["sc"], res["A"]["em"]], "B": [res["B"]["pred"], res["B"]["sc"], res["B"]["em"]],
                 "C": [res["C"]["pred"], res["C"]["sc"], res["C"]["em"]], "goldInA": a_has, "goldInOCR": b_has})

print("PATTERN", json.dumps(dict(pattern)))
print("HINT", json.dumps({f"{c}:{h}": n for (c, h), n in sorted(hint.items())}))
print("LATENCY", json.dumps({c: {k: round(v / max(1, l["n"]), 2) for k, v in l.items() if k != "n"} for c, l in lat.items()}))
print("NDISAGREE", len(rows))
for r in rows:
    for c in "ABC":
        p = r[c][0]
        r[c][0] = (p[:60] if isinstance(p, str) else p)
    print("ROW", json.dumps(r, ensure_ascii=False))
json.dump(rows, open("disagreements_auto.json", "w"), ensure_ascii=False, indent=1)
