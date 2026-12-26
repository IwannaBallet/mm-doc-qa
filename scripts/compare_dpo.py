"""Before/after DPO on the same test questions: flips, exact McNemar test, scale-only errors, training curve."""
import argparse
import json
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import parse_pred_lenient, score  # noqa: E402
from tatdqa import load_sample  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sample", type=Path, required=True)
ap.add_argument("--base", type=Path, required=True)
ap.add_argument("--dpo", type=Path, required=True)
ap.add_argument("--train-log", type=Path, default=None)
a = ap.parse_args()

gold = {it.qid: it for it in load_sample(a.sample)}


def judge(path):
    out = {}
    for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        it = gold[r["qid"]]
        ans, sc, parsed, _ = parse_pred_lenient(r["raw"])
        s = score(it.answer, it.scale, ans, sc) if parsed else {"em": 0.0, "value_ok": 0.0, "scale_ok": 0.0}
        out[r["qid"]] = {"em": s["em"], "scale_only": float(s["em"] == 0 and s.get("value_ok", 0) == 1 and s.get("scale_ok", 1) == 0),
                         "parsed": parsed, "out_tokens": r.get("output_tokens", 0)}
    return out


b, d = judge(a.base), judge(a.dpo)
qs = sorted(set(b) & set(d))
up = [q for q in qs if b[q]["em"] == 0 and d[q]["em"] == 1]
down = [q for q in qs if b[q]["em"] == 1 and d[q]["em"] == 0]
n = len(up) + len(down)
p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(len(up), len(down)) + 1)) / 2 ** n) if n else 1.0
res = {"n": len(qs), "em_base": round(sum(b[q]["em"] for q in qs) / len(qs), 4),
       "em_dpo": round(sum(d[q]["em"] for q in qs) / len(qs), 4),
       "wrong_to_right": len(up), "right_to_wrong": len(down), "mcnemar_exact_p": round(p, 4),
       "scale_only_base": int(sum(b[q]["scale_only"] for q in qs)), "scale_only_dpo": int(sum(d[q]["scale_only"] for q in qs)),
       "parse_base": round(sum(b[q]["parsed"] for q in qs) / len(qs), 4),
       "parse_dpo": round(sum(d[q]["parsed"] for q in qs) / len(qs), 4),
       "out_tokens_base": round(sum(b[q]["out_tokens"] for q in qs) / len(qs), 1),
       "out_tokens_dpo": round(sum(d[q]["out_tokens"] for q in qs) / len(qs), 1)}
by_type = {}
for q in qs:
    t = gold[q].answer_type
    x = by_type.setdefault(t, [0, 0, 0])
    x[0] += 1; x[1] += b[q]["em"]; x[2] += d[q]["em"]
res["by_type"] = {t: {"n": x[0], "base": round(x[1] / x[0], 3), "dpo": round(x[2] / x[0], 3)} for t, x in by_type.items()}
print("COMPARE", json.dumps(res))
print("FLIPS_UP", json.dumps(up))
print("FLIPS_DOWN", json.dumps(down))
if a.train_log and a.train_log.exists():
    log = json.loads(a.train_log.read_text())["log"]
    if log:
        k = max(1, len(log) // 5)
        first, last = log[:k], log[-k:]
        avg = lambda rows, f: round(sum(r[f] for r in rows) / len(rows), 4)
        print("TRAINLOG", json.dumps({"steps": len(log), "loss_first": avg(first, "loss"), "loss_last": avg(last, "loss"),
                                      "acc_first": avg(first, "reward_acc"), "acc_last": avg(last, "reward_acc"),
                                      "margin_last": avg(last, "margin"), "minutes": log[-1]["elapsed_min"]}))
