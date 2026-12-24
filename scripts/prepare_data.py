"""Find TAT-DQA files wherever they landed (e.g. a Kaggle dataset under
/kaggle/input) and lay them out the way the rest of the code expects:

  <out>/qa.json            the QA file of the chosen split
  <out>/tat_docs/<uid>.pdf  (symlinks, one flat folder)
  <out>/tat_docs/<uid>.json

Zip files under --src are extracted into <out>/extracted first, because a
Kaggle dataset may keep an uploaded zip as a zip.

  python scripts/prepare_data.py --src /kaggle/input --out /kaggle/working/data --split dev
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path


def is_qa_file(p: Path) -> bool:
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(data, list) and bool(data) and isinstance(data[0], dict) \
        and "questions" in data[0] and "doc" in data[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="dev", help="train | dev | test (test has no answers)")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    roots = [s for s in a.src if s.exists()]
    for src in roots[:]:
        for z in src.rglob("*.zip"):
            dest = a.out / "extracted" / z.stem
            if not dest.exists():
                print("unzip", z)
                with zipfile.ZipFile(z) as f:
                    f.extractall(dest)
        roots.append(a.out / "extracted")

    pdfs: dict[str, Path] = {}
    jsons: list[Path] = []
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob("*"):
            if p.suffix.lower() == ".pdf":
                pdfs.setdefault(p.stem, p)
            elif p.suffix.lower() == ".json":
                jsons.append(p)

    doc_json = {p.stem: p for p in jsons if p.stem in pdfs}
    qa_files = [p for p in jsons if p.stem not in pdfs and p.stat().st_size > 0 and is_qa_file(p)]
    if not qa_files:
        raise SystemExit("No TAT-DQA QA json found (a list of {doc, questions}). Check the dataset upload.")
    split = [p for p in qa_files if a.split in p.name.lower()]
    qa = (split or qa_files)[0]
    print("QA files found:", [p.name for p in qa_files])
    print("using:", qa)

    docs = a.out / "tat_docs"
    docs.mkdir(exist_ok=True)
    n = 0
    for uid, pdf in pdfs.items():
        if uid not in doc_json:
            continue
        for src, dst in ((pdf, docs / f"{uid}.pdf"), (doc_json[uid], docs / f"{uid}.json")):
            if not dst.exists():
                dst.symlink_to(src.resolve())
        n += 1
    qa_out = a.out / "qa.json"
    if qa_out.exists() or qa_out.is_symlink():
        qa_out.unlink()
    qa_out.symlink_to(qa.resolve())

    data = json.loads(qa.read_text(encoding="utf-8"))
    need = {e["doc"]["uid"] for e in data}
    have = sum(1 for u in need if (docs / f"{u}.pdf").exists())
    print(f"documents with pdf+json: {n}; this split needs {len(need)}, found {have}")
    if have == 0:
        raise SystemExit("No documents of this split were found next to the QA file.")


if __name__ == "__main__":
    main()
