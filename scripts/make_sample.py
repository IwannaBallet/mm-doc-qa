"""Draw the stratified sample from a TAT-DQA QA file.

  python scripts/make_sample.py --qa data/tatdqa_dataset_dev.json --n 300 --out data/sample_300.json
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tatdqa import load_items, save_sample, stratified_sample  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--qa", type=Path, required=True)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--docs", type=Path, default=None, help="if given, drop items whose PDF/JSON is missing")
a = ap.parse_args()

items = load_items(a.qa)
if a.docs:
    items = [it for it in items if (a.docs / f"{it.doc_uid}.pdf").exists() and (a.docs / f"{it.doc_uid}.json").exists()]
sample = stratified_sample(items, a.n, a.seed)
a.out.parent.mkdir(parents=True, exist_ok=True)
save_sample(sample, a.out)
print(f"pool {len(items)} -> sample {len(sample)}")
print("pool  :", dict(Counter(i.answer_type for i in items)))
print("sample:", dict(Counter(i.answer_type for i in sample)))
