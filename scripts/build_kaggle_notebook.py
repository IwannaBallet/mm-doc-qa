"""Build kaggle/mm_doc_qa_kaggle.ipynb: one self-contained notebook that writes
the project's code into /kaggle/working, so nothing else has to be uploaded
except the TAT-DQA data.

  python scripts/build_kaggle_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["src/tatdqa.py", "src/inputs.py", "src/prompts.py", "src/models.py", "src/run.py",
         "src/evaluate.py", "scripts/make_sample.py", "scripts/prepare_data.py", "tests/smoke_test.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


cells = [md("""
# 재무 문서 QA: 텍스트 vs OCR vs 이미지 (Kaggle 무료 GPU판)

같은 TAT-DQA 질문을 세 가지 입력으로 풀어 비교합니다.
A = 데이터셋 제공 텍스트, B = Tesseract OCR 텍스트, C = 페이지 이미지.

**시작 전 설정 (오른쪽 패널 Settings)**
- Accelerator: **GPU T4 x2** (T4 한 장이어도 됨)
- Internet: **On** (모델과 패키지를 받을 때 필요. 전화번호 인증이 된 계정이어야 켜짐)
- Add Input: TAT-DQA를 올린 **비공개 데이터셋**

**권장 순서**
1. 맨 아래까지 한 번 실행 (`LIMIT = 10`, 조건별 10문항). 4번째 셀 출력에서 답이 정상적인 글자로 나오는지 확인.
2. `LIMIT = None`으로 바꾸고 오른쪽 위 **Save Version → Save & Run All (Commit)**. 브라우저를 닫아도 백그라운드로 돌고, 끝나면 Output 탭에 결과가 남습니다.
"""),
         code("""
# ---- 설정 ----
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"   # 더 빠르게: "Qwen/Qwen2.5-VL-3B-Instruct"
QUANT = "4bit"        # 7B를 T4 16GB에 올리려면 4bit. 3B는 "none"
DTYPE = "fp32"        # T4는 bf16이 없고, fp16은 Qwen-VL에서 NaN·깨진 출력이 날 수 있어 fp32
MAX_PIXELS = 1024 * 28 * 28   # 이미지 1장당 최대 픽셀 (이미지 토큰 수 상한). 결과표에 함께 적기
N_QUESTIONS = 150     # 답 유형별 층화 샘플
SEED = 42
SPLIT = "dev"         # test에는 정답이 없음
CONDITIONS = ["A", "B", "C"]
LIMIT = 10            # 확인용. 전체 실행은 None
WORK = "/kaggle/working"
"""),
         code("""
!apt-get -qq update > /dev/null && apt-get -qq install -y tesseract-ocr > /dev/null && tesseract --version | head -1
!pip -q install "transformers>=4.49" accelerate qwen-vl-utils pymupdf pytesseract bitsandbytes reportlab
"""),
         md("""
## 데이터 받기
Add Input으로 TAT-DQA 데이터셋을 붙였으면 이 셀은 건너뜁니다.
붙인 게 없으면 공식 페이지(nextplusplus.github.io/TAT-DQA)의 Google Drive 폴더에서 바로 받습니다.
Drive가 "다운로드 한도 초과"로 막으면, 파일을 직접 받아 비공개 Kaggle 데이터셋으로 올리고 Add Input으로 붙이세요.
"""),
         code("""
DRIVE_FOLDER = "https://drive.google.com/drive/folders/1SGpZyRWqycMd_dZim1ygvWhl5KdJYDR2"
import glob
if glob.glob("/kaggle/input/**/*.json", recursive=True):
    print("Add Input 데이터를 씁니다")
else:
    !pip -q install gdown
    !gdown --folder {DRIVE_FOLDER} -O {WORK}/raw --remaining-ok
    !find {WORK}/raw -maxdepth 3 | head -30
"""),
         md("## 코드 파일 쓰기 (수정할 필요 없음)")]

for f in FILES:
    body = (ROOT / f).read_text(encoding="utf-8")
    cells.append(code(f"%%writefile /kaggle/working/mm-doc-qa/{f}\n" + body))
# %%writefile does not create folders, so make them first (inserted before the file cells)
cells.insert(6, code("""
import os
for d in ("src", "scripts", "tests"):
    os.makedirs(f"{WORK}/mm-doc-qa/{d}", exist_ok=True)
"""))

cells += [md("## 1. GPU 없이 파이프라인 점검"),
          code("""
%cd {WORK}/mm-doc-qa
!python tests/smoke_test.py
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""),
          md("## 2. 데이터 정리와 샘플링"),
          code("""
!python scripts/prepare_data.py --src /kaggle/input {WORK}/raw --out {WORK}/data --split {SPLIT}
!python scripts/make_sample.py --qa {WORK}/data/qa.json --n {N_QUESTIONS} --seed {SEED} \\
    --docs {WORK}/data/tat_docs --out {WORK}/data/sample.json
"""),
          md("## 3. 실행 (중간에 끊겨도 다시 실행하면 이어서 함)"),
          code("""
import subprocess, sys
tag = MODEL.split("/")[-1] + ("" if QUANT == "none" else "-" + QUANT)
for c in CONDITIONS:
    cmd = [sys.executable, "src/run.py", "--condition", c, "--sample", f"{WORK}/data/sample.json",
           "--docs", f"{WORK}/data/tat_docs", "--out", f"{WORK}/runs/{tag}_{c}.jsonl",
           "--cache", f"{WORK}/cache", "--backend", "hf", "--model", MODEL,
           "--quant", QUANT, "--dtype", DTYPE, "--max-pixels", str(MAX_PIXELS)]
    if LIMIT:
        cmd += ["--limit", str(LIMIT)]
    print(">>", c, flush=True)
    subprocess.run(cmd, check=True)
"""),
          md("## 4. 출력 확인 (빈 답, `!!!!` 같은 깨진 글자, error가 많으면 설정을 바꿔야 함)"),
          code("""
import json
for c in CONDITIONS:
    rows = [json.loads(l) for l in open(f"{WORK}/runs/{tag}_{c}.jsonl")]
    errs = sum(1 for r in rows if r["error"])
    print(f"== {c}: {len(rows)} rows, errors {errs}")
    for r in rows[:3]:
        print("  ", r["qid"], "|", (r["raw"] or r["error"])[-160:].replace("\\n", " "))
"""),
          md("## 5. 평가"),
          code("""
runs = " ".join(f"{WORK}/runs/{tag}_{c}.jsonl" for c in CONDITIONS)
!python src/evaluate.py --sample {WORK}/data/sample.json --runs {runs} --outdir {WORK}/results/{tag}
!cat {WORK}/results/{tag}/summary.json
"""),
          code("""
# 결과 묶음 (Output 탭에서 내려받기)
!cd {WORK} && zip -qr results_{tag}.zip results runs data/sample.json && ls -lh results_{tag}.zip
"""),
          ]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "kaggle" / "mm_doc_qa_kaggle.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out, len(cells), "cells")
