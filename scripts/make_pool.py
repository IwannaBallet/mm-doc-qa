"""Training pool for DPO: dev questions whose documents are NOT in the 150-question test sample.

Keeping whole documents out (not just questions) stops the model from seeing a test page during training.

  python scripts/make_pool.py --qa data/qa.json --docs data/tat_docs --test data/sample.json --n 400 --out data/pool.json
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tatdqa import load_items, load_sample, save_sample, stratified_sample  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--qa", type=Path, required=True)
ap.add_argument("--docs", type=Path, required=True)
ap.add_argument("--test", type=Path, required=True)
ap.add_argument("--exclude", type=Path, nargs="*", default=[],
                help="other sample/pool files whose questions and documents must not be reused (e.g. the v1 pool)")
ap.add_argument("--n", type=int, default=400)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()

test = load_sample(a.test)
test_docs = {it.doc_uid for it in test}
test_q = {it.qid for it in test}
ex = [it for f in a.exclude for it in load_sample(f)]
ex_docs, ex_q = {it.doc_uid for it in ex}, {it.qid for it in ex}
items = [it for it in load_items(a.qa)
         if it.doc_uid not in test_docs and it.qid not in test_q
         and it.doc_uid not in ex_docs and it.qid not in ex_q
         and (a.docs / f"{it.doc_uid}.pdf").exists()]
pool = stratified_sample(items, a.n, a.seed)
assert not ({it.doc_uid for it in pool} & (test_docs | ex_docs))
save_sample(pool, a.out)
print(f"eligible {len(items)} (test docs excluded: {len(test_docs)}) -> pool {len(pool)}")
print("pool:", dict(Counter(i.answer_type for i in pool)))
