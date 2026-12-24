"""TAT-DQA loading and stratified sampling.

TAT-DQA layout (from the official dataset page):
  - QA json: list of {"doc": {"uid", "page", "source"}, "questions": [ {...} ]}
    question fields: uid, order, question, answer, derivation,
                     answer_type (span|spans|arithmetic|counting),
                     scale (""|thousand|million|billion|percent), req_comparison,
                     facts, block_mapping
  - docs/<uid>.pdf   : the document (at most 3 pages)
  - docs/<uid>.json  : PDF-reader or commercial-OCR text with blocks and bboxes
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Item:
    qid: str
    doc_uid: str
    page: int | None
    question: str
    answer: object
    answer_type: str
    scale: str
    derivation: str

    def to_dict(self) -> dict:
        return asdict(self)


def load_items(qa_json: Path) -> list[Item]:
    data = json.loads(Path(qa_json).read_text(encoding="utf-8"))
    items: list[Item] = []
    for entry in data:
        doc = entry.get("doc", {})
        for q in entry.get("questions", []):
            items.append(
                Item(
                    qid=q["uid"],
                    doc_uid=doc.get("uid", ""),
                    page=doc.get("page"),
                    question=q["question"],
                    answer=q.get("answer"),
                    answer_type=q.get("answer_type", "unknown"),
                    scale=q.get("scale", "") or "",
                    derivation=q.get("derivation", "") or "",
                )
            )
    return items


def stratified_sample(items: list[Item], n: int, seed: int = 42) -> list[Item]:
    """Sample n items, keeping each answer_type's share of the full set.

    Every answer type gets at least one item when n allows it.
    """
    by_type: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        by_type[it.answer_type].append(it)
    rng = random.Random(seed)
    total = len(items)
    n = min(n, total)
    quotas = {t: max(1, round(n * len(v) / total)) for t, v in by_type.items()}
    # fix rounding so quotas sum to n
    diff = n - sum(quotas.values())
    order = sorted(by_type, key=lambda t: len(by_type[t]), reverse=True)
    i = 0
    while diff != 0 and order:
        t = order[i % len(order)]
        if diff > 0 and quotas[t] < len(by_type[t]):
            quotas[t] += 1
            diff -= 1
        elif diff < 0 and quotas[t] > 1:
            quotas[t] -= 1
            diff += 1
        i += 1
        if i > 10 * len(order) * max(1, abs(diff)):
            break
    sample: list[Item] = []
    for t, pool in by_type.items():
        sample.extend(rng.sample(pool, min(quotas[t], len(pool))))
    rng.shuffle(sample)
    return sample


def save_sample(sample: list[Item], path: Path) -> None:
    Path(path).write_text(
        json.dumps([it.to_dict() for it in sample], ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


def load_sample(path: Path) -> list[Item]:
    return [Item(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]
