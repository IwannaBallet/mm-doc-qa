"""Score the three conditions, build the cost table, and list disagreements.

  python src/evaluate.py --sample data/sample_300.json \
      --runs runs/qwen7b_A.jsonl runs/qwen7b_B.jsonl runs/qwen7b_C.jsonl \
      --gpu-usd-per-hour 0.44 --outdir results/

Also writes results/pred_<cond>.json in the official TAT format
({qid: [answer, scale]}) so the official tatqa_eval.py can be run as the
headline metric. The scores here are a quick check, not a replacement.
"""
from __future__ import annotations

import argparse
import os
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from tatdqa import load_sample  # noqa: E402

JSON_RE = re.compile(r"\{[^{}]*\"answer\"[^{}]*\}", re.S)
SCALES = {"", "thousand", "million", "billion", "percent"}
ZERO = {"em": 0.0, "f1": 0.0, "value_ok": 0.0, "scale_ok": 0.0}


def parse_pred(raw: str) -> tuple[object, str, bool]:
    """Strict: take the last {"answer": ..., "scale": ...} JSON object in the output."""
    for m in reversed(JSON_RE.findall(raw or "")):
        try:
            d = json.loads(m)
            scale = str(d.get("scale", "") or "").lower()
            return d.get("answer"), scale if scale in SCALES else "", True
        except json.JSONDecodeError:
            continue
    return None, "", False


LOOSE_OBJ_RE = re.compile(r"\{[^{}]*['\"]answer['\"][^{}]*\}", re.S)
ANS_KEY_RE = re.compile(r"['\"]answer['\"]\s*:\s*", re.S)
SCALE_KEY_RE = re.compile(r"['\"]scale['\"]\s*:\s*['\"]([A-Za-z]*)['\"]")
PHRASE_RE = re.compile(r"(?:final answer|answer)\s*(?:is|:)\s*(.+)$", re.I)
UNIT_RE = re.compile(r"\s*(%|percent|thousand|million|billion)\s*\.?$", re.I)


def _split_unit(text: str) -> tuple[str, str]:
    """'12.5%' -> ('12.5', 'percent'); '$3.2 million' -> ('$3.2', 'million')."""
    t = text.strip().strip("*`").strip().rstrip(".").strip()
    m = UNIT_RE.search(t)
    if not m:
        return t, ""
    unit = m.group(1).lower()
    return t[: m.start()].strip(), "percent" if unit in ("%", "percent") else unit


def _maybe_list(val):
    """'["a", "b"]' written as plain text -> ["a", "b"]."""
    if isinstance(val, str) and val.startswith("[") and val.endswith("]"):
        try:
            out = json.loads(val)
            return out if isinstance(out, list) else val
        except json.JSONDecodeError:
            items = re.findall(r"['\"]([^'\"]+)['\"]", val)
            return items or val
    return val


def _value_after_key(raw: str, start: int):
    """Read a JSON-ish value that starts at raw[start] (list, quoted string, or bare token)."""
    rest = raw[start:].lstrip()
    if rest.startswith("["):
        end = rest.find("]")
        chunk = rest[: end + 1] if end != -1 else rest
        try:
            return json.loads(chunk.replace("'", '"'))
        except json.JSONDecodeError:
            items = re.findall(r"['\"]([^'\"]+)['\"]", chunk)
            return items or None
    if rest[:1] in ('"', "'"):
        q = rest[0]
        end = rest.find(q, 1)
        return rest[1:end] if end != -1 else rest[1:].split("\n")[0]
    num = re.match(r"[-$(]*\d[\d,]*(?:\.\d+)?\)?\s*%?", rest)
    if num:
        return num.group(0).strip()
    tok = re.match(r"[^,}\n]+", rest)
    return tok.group(0).strip() if tok else None


def parse_pred_lenient(raw: str) -> tuple[object, str, bool, str]:
    """Strict JSON first; if that fails, recover the answer from common non-JSON forms.

    Returns (answer, scale, parsed, how) where how is "json", one of the fallback
    names, or "" when nothing could be read. Fallbacks, in order:
      loose_obj : single quotes / Python-style dict, e.g. {'answer': 3, 'scale': ''}
      key       : an "answer": value pair without a closed object (cut off, broken JSON)
      phrase    : "The answer is X" / "Answer: X" on the last lines
      bare      : the whole output is one line, e.g. "22626", "12.5%" or a one-sentence answer
    """
    ans, sc, ok = parse_pred(raw)
    if ok:
        return ans, sc, True, "json"
    raw = (raw or "").strip()
    if not raw:
        return None, "", False, ""
    for m in reversed(LOOSE_OBJ_RE.findall(raw)):
        try:
            import ast
            d = ast.literal_eval(m)
            if isinstance(d, dict) and "answer" in d:
                scale = str(d.get("scale", "") or "").lower()
                return d["answer"], scale if scale in SCALES else "", True, "loose_obj"
        except (ValueError, SyntaxError):
            pass
    keys = list(ANS_KEY_RE.finditer(raw))
    if keys:
        val = _value_after_key(raw, keys[-1].end())
        if val not in (None, ""):
            sm = SCALE_KEY_RE.search(raw[keys[-1].start():])
            scale = sm.group(1).lower() if sm else ""
            if isinstance(val, str):
                val, unit = _split_unit(val)
                scale = scale or unit
            return val, scale if scale in SCALES else "", True, "key"
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    for line in reversed(lines[-3:]):
        pm = PHRASE_RE.search(line)
        if pm and pm.group(1).strip():
            val, unit = _split_unit(pm.group(1))
            if val:
                return _maybe_list(val), unit, True, "phrase"
    if len(lines) == 1 and len(lines[0]) <= 400:
        val, unit = _split_unit(lines[0])
        if val:
            return _maybe_list(val), unit, True, "bare"
    return None, "", False, ""


def _to_num(x) -> float | None:
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        s = re.sub(r"\s+", "", x).replace(",", "").replace("$", "").replace("%", "")
        if re.fullmatch(r"\(?-?\d+(\.\d+)?\)?", s):
            neg = s.startswith("(") or s.startswith("-")
            v = float(s.strip("()-"))
            return -v if neg else v
    return None


def _norm(x) -> str:
    if isinstance(x, list):
        return " | ".join(sorted(_norm(v) for v in x))
    return re.sub(r"[^a-z0-9.\- ]", "", str(x).lower()).strip()


def _tokens(x) -> list[str]:
    return _norm(x).replace("|", " ").split()


def _unwrap(x):
    """TAT-DQA stores many single answers as a one-item list, e.g. ["22,626"]."""
    return x[0] if isinstance(x, list) and len(x) == 1 else x


MULT = {"": 1.0, "thousand": 1e3, "million": 1e6, "billion": 1e9, "percent": 1.0}
UNIT_IN_TEXT = re.compile(r"^(.*?)\s*(%|percent|thousand|million|billion)\s*$", re.I)


def _num_unit(x, scale: str):
    """Number and unit kind, with the scale applied: ("$9 million", "") -> (9e6, False).

    The unit can come from the scale field or be written inside the answer
    ("12.5%", "$9 million"). Percent stays a separate kind so 12.5% never equals 12.5.
    Returns None when x is not a number.
    """
    scale = (scale or "").lower()
    if isinstance(x, str):
        m = UNIT_IN_TEXT.match(x.strip())
        if m:
            unit = m.group(2).lower()
            unit = "percent" if unit in ("%", "percent") else unit
            if scale in ("", unit):
                x, scale = m.group(1), unit
    v = _to_num(x)
    if v is None:
        return None
    return v * MULT.get(scale, 1.0), scale == "percent"


# Default follows the TAT-QA metric: numbers equal after rounding to 2 decimals.
# MMQA_REL_TOL=0.01 adds a looser 1% relative tolerance, reported only as a side number.
REL_TOL = float(os.environ.get("MMQA_REL_TOL", "0"))


def _close(a: float, b: float) -> bool:
    if round(a, 2) == round(b, 2):
        return True
    return REL_TOL > 0 and abs(a) > 0 and abs(a - b) / abs(a) < REL_TOL


def _num_match(g, p) -> bool:
    return g[1] == p[1] and _close(g[0], p[0])


def score(gold, gold_scale: str, pred, pred_scale: str) -> dict:
    """Numbers are compared after applying the scale (value x thousand/million/billion),
    so 22626 with no scale does not equal 22,626 thousand, and "$9 million" equals
    9 with scale million. Lists of numbers are matched order-free the same way.
    Text answers use normalized exact match and token F1.
    """
    gold, pred = _unwrap(gold), _unwrap(pred)
    scale_ok = float((gold_scale or "") == (pred_scale or ""))
    g_num, p_num = _num_unit(gold, gold_scale), _num_unit(pred, pred_scale)
    if g_num is not None and p_num is not None:
        em = float(_num_match(g_num, p_num))
        value_ok = float(_close(_to_num(_strip_unit(gold)) or 0.0, _to_num(_strip_unit(pred)) or 0.0))
        return {"em": em, "f1": em, "value_ok": max(value_ok, em), "scale_ok": scale_ok}
    if isinstance(gold, list) and isinstance(pred, list) and len(gold) == len(pred) and gold:
        gn = [_num_unit(v, gold_scale) for v in gold]
        pn = [_num_unit(v, pred_scale) for v in pred]
        if all(gn) and all(pn):
            left = list(pn)
            hit = 0
            for g in gn:
                for i, q in enumerate(left):
                    if _num_match(g, q):
                        hit += 1
                        left.pop(i)
                        break
            em = float(hit == len(gn))
            return {"em": em, "f1": hit / len(gn), "value_ok": em, "scale_ok": scale_ok}
    # Text answers: like the TAT-QA metric, an exact match also needs the same scale.
    em = float(_norm(gold) == _norm(pred)) * scale_ok
    gt, pt = _tokens(gold), _tokens(pred)
    common = sum((Counter(gt) & Counter(pt)).values())
    f1 = 0.0 if not gt or not pt or common == 0 else 2 * common / (len(gt) + len(pt))
    return {"em": em, "f1": max(f1, em), "value_ok": em, "scale_ok": scale_ok}


def _strip_unit(x):
    if isinstance(x, str):
        m = UNIT_IN_TEXT.match(x.strip())
        if m:
            return m.group(1)
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--outdir", type=Path, default=Path("results"))
    ap.add_argument("--gpu-usd-per-hour", type=float, default=0.0, help="for local GPU runs")
    ap.add_argument("--usd-per-1m-in", type=float, default=0.0, help="for API runs")
    ap.add_argument("--strict", action="store_true",
                    help="JSON-only parsing (the first scoring); default also reads non-JSON answers")
    ap.add_argument("--usd-per-1m-out", type=float, default=0.0, help="for API runs")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    gold = {it.qid: it for it in load_sample(args.sample)}
    per_q: dict[str, dict] = defaultdict(dict)
    summary = []
    recovered_log = []

    for run in args.runs:
        recs = [json.loads(l) for l in run.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not recs:
            continue
        cond, model = recs[0]["condition"], recs[0]["model"]
        agg = Counter()
        by_type = defaultdict(lambda: Counter())
        official = {}
        hows = Counter()
        for r in recs:
            it = gold.get(r["qid"])
            if it is None:
                continue
            s_ans, s_sc, s_parsed = parse_pred(r["raw"])
            s_strict = score(it.answer, it.scale, s_ans, s_sc) if s_parsed else ZERO
            if args.strict:
                ans, sc, parsed, how = s_ans, s_sc, s_parsed, "json" if s_parsed else ""
            else:
                ans, sc, parsed, how = parse_pred_lenient(r["raw"])
            s = score(it.answer, it.scale, ans, sc) if parsed else ZERO
            official[r["qid"]] = [ans if ans is not None else "", sc]
            hows[how or "unparsed"] += 1
            if how not in ("json", ""):
                recovered_log.append({"qid": r["qid"], "condition": cond, "how": how,
                                      "raw": r["raw"][-300:], "pred": ans, "scale": sc,
                                      "gold": it.answer, "gold_scale": it.scale, "em": s["em"]})
            agg.update({"em_strict": s_strict["em"], "f1_strict": s_strict["f1"],
                        "parsed_strict": float(s_parsed), "recovered": float(how not in ("json", "")),
                        "recovered_right": float(how not in ("json", "") and s["em"] == 1.0)})
            secs = r["latency_s"] + r["prep_s"]
            cost = (secs / 3600 * args.gpu_usd_per_hour
                    + r["input_tokens"] / 1e6 * args.usd_per_1m_in
                    + r["output_tokens"] / 1e6 * args.usd_per_1m_out)
            agg.update({"n": 1, "em": s["em"], "f1": s["f1"], "parsed": float(parsed),
                        "errors": float(r["error"] is not None), "in_tok": r["input_tokens"],
                        "out_tok": r["output_tokens"], "secs": secs, "cost": cost})
            by_type[it.answer_type].update({"n": 1, "em": s["em"]})
            per_q[r["qid"]][cond] = {"pred": ans, "scale": sc, **s}

        n = agg["n"] or 1
        summary.append({
            "condition": cond, "model": model, "n": agg["n"],
            "EM": round(agg["em"] / n, 4), "F1": round(agg["f1"] / n, 4),
            "parse_rate": round(agg["parsed"] / n, 4), "errors": int(agg["errors"]),
            "EM_strict": round(agg["em_strict"] / n, 4), "F1_strict": round(agg["f1_strict"] / n, 4),
            "parse_rate_strict": round(agg["parsed_strict"] / n, 4),
            "recovered": int(agg["recovered"]), "recovered_right": int(agg["recovered_right"]),
            "parse_how": dict(hows),
            "avg_in_tokens": round(agg["in_tok"] / n, 1), "avg_out_tokens": round(agg["out_tok"] / n, 1),
            "avg_secs": round(agg["secs"] / n, 3), "usd_per_1k_q": round(agg["cost"] / n * 1000, 4),
            **{f"EM_{t}": round(c["em"] / c["n"], 4) for t, c in sorted(by_type.items())},
        })
        (args.outdir / f"pred_{cond}.json").write_text(json.dumps(official, ensure_ascii=False, indent=1), encoding="utf-8")

    (args.outdir / "recovered.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recovered_log), encoding="utf-8")
    (args.outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    # Disagreements: questions where the conditions are not all right or all wrong.
    with (args.outdir / "disagreements.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "doc_uid", "answer_type", "question", "gold", "gold_scale",
                    "A_pred", "A_ok", "B_pred", "B_ok", "C_pred", "C_ok", "category", "note"])
        for qid, conds in per_q.items():
            oks = {c: conds[c]["em"] for c in conds}
            if len(set(oks.values())) <= 1:
                continue
            it = gold[qid]
            row = [qid, it.doc_uid, it.answer_type, it.question, it.answer, it.scale]
            for c in ("A", "B", "C"):
                row += [conds.get(c, {}).get("pred"), oks.get(c)]
            w.writerow(row + ["", ""])  # category/note filled by hand

    for s in summary:
        print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
