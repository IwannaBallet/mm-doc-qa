"""Why did DPO hurt? Pair lengths, scale fields, output style before/after."""
import glob, json, re, sys, statistics as st, collections as C
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "src"))
from evaluate import parse_pred_lenient, score
from tatdqa import load_sample

def find(name):
    h = sorted(glob.glob("/kaggle/input/**/" + name, recursive=True), key=lambda p: "kakao-vlm-dpo" not in p)
    print("FOUND", name, h[:3]); return h[0]

pairs = [json.loads(l) for l in open(find("pairs.jsonl")) if l.strip()]
gold = {it.qid: it for it in load_sample(find("data_sample.json"))}
SC = re.compile(r'"scale"\s*:\s*"([^"]*)"')
def scale_field(t):
    m = SC.findall(t); return m[-1] if m else None
L = lambda t: len(t.split())

for kind in ["natural", "scale"]:
    ps = [p for p in pairs if p["kind"] == kind]
    if not ps: continue
    lc = [L(p["chosen"]) for p in ps]; lr = [L(p["rejected"]) for p in ps]
    print("PAIRLEN", kind, json.dumps({"n": len(ps), "chosen_words_mean": round(st.mean(lc), 1), "rejected_words_mean": round(st.mean(lr), 1),
          "chosen_shorter_share": round(sum(a < b for a, b in zip(lc, lr)) / len(ps), 3),
          "chosen_median": st.median(lc), "rejected_median": st.median(lr)}))
    cs = C.Counter((scale_field(p["chosen"]), scale_field(p["rejected"])) for p in ps)
    print("PAIRSCALE", kind, json.dumps({f"{a}->{b}": n for (a, b), n in cs.most_common(12)}))
    by_t = C.Counter(p["answer_type"] for p in ps); print("PAIRTYPE", kind, json.dumps(by_t))

# does the chosen text's scale field match the gold scale of its pool question? (pool gold not in sample; use pool.json)
pg = {it.qid: (it.scale or "") for it in load_sample(find("pool.json"))}
mis = C.Counter()
for p in pairs:
    g = pg.get(p["qid"]); f = scale_field(p["chosen"])
    if g is not None and f is not None:
        mis[(p["kind"], "match" if f == g else f"field={f!r} gold={g!r}")] += 1
print("CHOSEN_VS_GOLD_SCALE", json.dumps({f"{k}|{v}": n for (k, v), n in mis.most_common(15)}))

def load(name):
    return {r["qid"]: r for r in map(json.loads, open(find(name)).read().splitlines())}
b, d = load("Qwen2.5-VL-3B-Instruct-base_C.jsonl"), load("Qwen2.5-VL-3B-Instruct-dpo_C.jsonl")
def j(r):
    it = gold[r["qid"]]; ans, sc, parsed, how = parse_pred_lenient(r["raw"])
    s = score(it.answer, it.scale, ans, sc) if parsed else {"em": 0, "value_ok": 0, "scale_ok": 0}
    return s, sc, how
stats = C.Counter(); ex = []
for q in sorted(set(b) & set(d)):
    it = gold[q]; sb, scb, hb = j(b[q]); sd, scd, hd = j(d[q])
    stats[f"base_scale_empty_when_gold_nonempty"] += int((it.scale or "") != "" and (scb or "") == "")
    stats[f"dpo_scale_empty_when_gold_nonempty"] += int((it.scale or "") != "" and (scd or "") == "")
    stats[f"base_scale_nonempty_when_gold_empty"] += int((it.scale or "") == "" and (scb or "") != "")
    stats[f"dpo_scale_nonempty_when_gold_empty"] += int((it.scale or "") == "" and (scd or "") != "")
    stats["gold_nonempty"] += int((it.scale or "") != "")
    stats["base_has_steps"] += int(L(b[q]["raw"]) > 25); stats["dpo_has_steps"] += int(L(d[q]["raw"]) > 25)
    stats["dpo_json_only"] += int(d[q]["raw"].strip().startswith("{"))
    stats["base_json_only"] += int(b[q]["raw"].strip().startswith("{"))
    if sb["em"] == 1 and sd["em"] == 0 and len(ex) < 8:
        ex.append({"type": it.answer_type, "q": it.question[:90], "gold": [it.answer, it.scale],
                   "base": b[q]["raw"][-160:], "dpo": d[q]["raw"][-220:]})
print("OUTSTYLE", json.dumps(stats))
for e in ex: print("DOWN_EX", json.dumps(e, ensure_ascii=False))
print("ANALYSIS DONE")
