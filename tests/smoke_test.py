"""CPU smoke test: fake 2-page document in the TAT-DQA format, run A and C with
the dry backend, then evaluate. No GPU, no download, no OCR binary needed.

  python tests/smoke_test.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evaluate import parse_pred, parse_pred_lenient, score  # noqa: E402
from inputs import build_input  # noqa: E402

tmp = Path(tempfile.mkdtemp())
docs = tmp / "docs"
docs.mkdir()
uid = "fakedoc0001"

c = canvas.Canvas(str(docs / f"{uid}.pdf"), pagesize=A4)
c.drawString(72, 760, "Revenue 2019: 200,657   Revenue 2018: 150,092 (in thousands)")
c.showPage()
c.drawString(72, 760, "Net income 2019: 50,565")
c.save()
(docs / f"{uid}.json").write_text(json.dumps({"pages": [
    {"bbox": [0, 0, 595, 842], "blocks": [{"uuid": "b1", "order": 1, "text": "Revenue 2019: 200,657   Revenue 2018: 150,092 (in thousands)", "bbox": [], "words": {}}]},
    {"bbox": [0, 0, 595, 842], "blocks": [{"uuid": "b2", "order": 1, "text": "Net income 2019: 50,565", "bbox": [], "words": {}}]},
]}))
qa = [{"doc": {"uid": uid, "page": 1, "source": "fake"}, "questions": [
    {"uid": f"q{i}", "order": i, "question": f"Q{i}?", "answer": a, "derivation": "", "answer_type": t, "scale": s}
    for i, (a, t, s) in enumerate([(50565, "span", "thousand"), (50565, "arithmetic", "thousand"),
                                   ("Revenue", "span", ""), (["2019", "2018"], "spans", ""), (2, "counting", "")])
]}]
(tmp / "qa.json").write_text(json.dumps(qa))

py = sys.executable
subprocess.run([py, ROOT / "scripts/make_sample.py", "--qa", tmp / "qa.json", "--n", "5",
                "--out", tmp / "sample.json", "--docs", docs], check=True)
for cond in ("A", "C"):
    subprocess.run([py, ROOT / "src/run.py", "--condition", cond, "--sample", tmp / "sample.json",
                    "--docs", docs, "--out", tmp / f"run_{cond}.jsonl", "--backend", "dry",
                    "--cache", tmp / "cache"], check=True)

a = build_input("A", docs, uid, tmp / "cache")
assert "[Page 2]" in a["text"] and "50,565" in a["text"], a
cimg = build_input("C", docs, uid, tmp / "cache")
assert len(cimg["images"]) == 2 and all(p.exists() for p in cimg["images"])

# scoring rules
assert parse_pred('work...\n{"answer": "50,565", "scale": "thousand"}') == ("50,565", "thousand", True)
assert parse_pred("22626") == (None, "", False)                        # strict misses bare answers
L = parse_pred_lenient
assert L('x\n{"answer": 3, "scale": ""}')[3] == "json"
assert L("22626")[:3] == ("22626", "", True) and L("22626")[3] == "bare"
assert L("12.5%")[:2] == ("12.5", "percent")
assert L("{'answer': ['a', 'b'], 'scale': ''}")[:2] == (["a", "b"], "")
assert L('steps...\n{"answer": 1,234.5, "scale": "million"}')[:2] == ("1,234.5", "million")  # broken JSON (unquoted number with comma)
assert L('steps...\n"answer": "Revenue", "scale": ""')[:3] == ("Revenue", "", True)
assert L("Step 1 ...\nThe answer is 4,500 thousand.")[:2] == ("4,500", "thousand")
assert L('["operating activities", "investing activities"]')[0] == ["operating activities", "investing activities"]
assert L("Final answer: [\"2020\", \"2021\"]")[0] == ["2020", "2021"]
assert L("")[2] is False and L("Long reasoning\nwith no answer here at all")[2] is False
assert score(50565, "thousand", "50,565", "thousand")["em"] == 1.0
assert score(50565, "thousand", "50565", "million")["em"] == 0.0      # right number, wrong scale
assert score(12.35, "percent", "12.346", "percent")["em"] == 1.0      # rounding tolerance
assert score(["2019", "2018"], "", ["2018", "2019"], "")["em"] == 1.0  # spans order-free
assert score(["22,626"], "thousand", "22626", "")["em"] == 0.0          # one-item list: scale still checked
assert score(["22,626"], "thousand", "22626", "")["value_ok"] == 1.0
assert score(["$1,150"], "thousand", ["1150"], "thousand")["em"] == 1.0
assert score(9, "million", "$9 million", "")["em"] == 1.0              # unit written inside the answer
assert score(9, "million", "$9 million", "million")["em"] == 1.0
assert score(12.99, "percent", "12.97%", "percent")["em"] == 0.0      # official-style: 2-decimal rounding only
import evaluate as _ev
_ev.REL_TOL = 0.01
assert score(12.99, "percent", "12.97%", "percent")["em"] == 1.0      # side metric: 1% relative tolerance
_ev.REL_TOL = 0.0
assert score(["13,428"], "million", "$ 13,428", "thousand")["em"] == 0.0   # space after $ still a number
assert score(["13,428"], "million", "$ 13,428", "million")["em"] == 1.0
assert score(["Debtors"], "", "Debtors", "thousand")["em"] == 0.0         # text needs same scale
assert score(12.5, "percent", "12.5", "")["em"] == 0.0                 # percent is its own kind
assert score(["$1,073.3", "$1,095.0"], "million", ["1073.3", "1095.0"], "thousand")["em"] == 0.0
assert score(["$1,073.3", "$1,095.0"], "million", ["1095.0", "1073.3"], "million")["em"] == 1.0
assert score(["51%", "57%"], "", [57, 51], "percent")["em"] == 1.0
assert score(["Debtors", "Cash"], "", ["Debtors: 415.9", "Cash: 0.2"], "")["em"] == 0.0

subprocess.run([py, ROOT / "src/evaluate.py", "--sample", tmp / "sample.json", "--runs",
                tmp / "run_A.jsonl", tmp / "run_C.jsonl", "--outdir", tmp / "results",
                "--gpu-usd-per-hour", "0.5"], check=True)
assert (tmp / "results/summary.json").exists() and (tmp / "results/pred_A.json").exists()
print("SMOKE TEST PASSED", tmp)
