# 같은 재무 문서, 텍스트로 줄까 이미지로 줄까

재무 보고서 페이지 질의응답(TAT-DQA)에서 같은 질문을 세 가지 입력으로 풀고 정확도, 비용, 속도를 비교합니다.
셋의 답이 엇갈리는 사례는 교차 모달 충돌(cross-modal conflict) 사례로 따로 분석합니다.

| 조건 | 모델이 받는 것 |
| --- | --- |
| A | 데이터셋이 제공하는 텍스트 (PDF 리더 추출, 스캔본은 상용 OCR) |
| B | 페이지를 이미지로 렌더링한 뒤 오픈소스 OCR(Tesseract 또는 PaddleOCR)로 뽑은 텍스트 |
| C | 페이지 이미지 그대로 (VLM이 직접 읽음) |

세 조건 모두 문서의 모든 페이지(최대 3쪽)를 쓰고, 프롬프트와 답 형식(`{"answer": ..., "scale": ...}`)이 같습니다. 기본 모델은 Qwen2.5-VL-7B-Instruct 하나로, 텍스트 조건(A, B)도 같은 모델로 풉니다.

## 폴더

```
src/tatdqa.py      데이터 로드, 답 유형별 층화 샘플링
src/inputs.py      조건 A/B/C 입력 만들기 (렌더링·OCR 결과는 cache/에 저장)
src/prompts.py     공통 프롬프트
src/models.py      hf(로컬 GPU) / openai(호환 API, vLLM 서버) / dry(테스트) 백엔드
src/run.py         한 조건 실행, JSONL로 기록 (중단 후 이어서 실행 가능)
src/evaluate.py    EM/F1, 답 유형별 EM, 비용표, 공식 평가용 예측 파일, 불일치 CSV
scripts/make_sample.py
tests/smoke_test.py  GPU 없이 파이프라인 점검
```

## 1. 데이터 준비

TAT-DQA는 공식 페이지(https://nextplusplus.github.io/TAT-DQA)의 Google Drive 링크에서 받습니다. 라이선스는 CC BY 4.0입니다.

```
data/tatdqa_dataset_dev.json      # 질문·정답
data/tat_docs/<uid>.pdf           # 문서 (최대 3쪽)
data/tat_docs/<uid>.json          # 블록·좌표가 있는 텍스트
```

공식 평가 스크립트 `tatqa_eval.py`는 https://github.com/NExTplusplus/TAT-DQA 에서 받아 `eval/`에 둡니다.

```bash
python scripts/make_sample.py --qa data/tatdqa_dataset_dev.json --n 300 \
    --docs data/tat_docs --out data/sample_300.json
```

## 2. 환경 (RunPod, 24GB GPU 1장)

```bash
apt-get update && apt-get install -y tesseract-ocr
pip install -r requirements.txt
python tests/smoke_test.py          # GPU 없이 먼저 확인
```

## 2-1. GPU가 없을 때: Kaggle 무료 T4

`kaggle/mm_doc_qa_kaggle.ipynb` 하나만 Kaggle에 올리면 코드 파일은 노트북이 직접 만듭니다.

1. TAT-DQA 파일(QA json, 문서 PDF·json 또는 그 zip)을 Kaggle **Datasets → New Dataset**에 비공개로 올립니다. zip 그대로 올려도 됩니다.
2. **Code → New Notebook → File → Import Notebook**으로 이 노트북을 엽니다.
3. Settings에서 Accelerator **GPU T4 x2**, Internet **On**, **Add Input**으로 1번 데이터셋을 붙입니다.
4. `LIMIT = 10`으로 끝까지 실행해 출력이 정상인지 보고, `LIMIT = None`으로 바꿔 **Save Version → Save & Run All**.

T4에는 bf16이 없고 Qwen-VL은 fp16에서 깨진 출력이 날 수 있어, 기본값은 7B 4비트(NF4, 비전 인코더는 양자화하지 않음) + fp32 계산입니다. 4비트 결과는 원래 계획(bf16 7B)과 조건이 다르므로 결과표에 적고, 큰 GPU가 생기면 같은 샘플로 다시 돌립니다. 노트북을 고치면 `python scripts/build_kaggle_notebook.py`로 다시 만듭니다.

## 3. 실행

```bash
# 10문항으로 먼저 확인
python src/run.py --condition C --sample data/sample_300.json --docs data/tat_docs \
    --out runs/qwen7b_C.jsonl --backend hf --limit 10

# 전체
for c in A B C; do
  python src/run.py --condition $c --sample data/sample_300.json --docs data/tat_docs \
      --out runs/qwen7b_$c.jsonl --backend hf
done
```

상용 API나 vLLM 서버와 비교하려면 `OPENAI_BASE_URL`, `OPENAI_API_KEY`를 설정하고 `--backend openai --model <모델명>`으로 실행합니다. 상용 API는 300문항 × 3조건 실행 전에 토큰 수로 비용을 먼저 계산해 둡니다.

## 4. 평가

```bash
python src/evaluate.py --sample data/sample_300.json \
    --runs runs/qwen7b_A.jsonl runs/qwen7b_B.jsonl runs/qwen7b_C.jsonl \
    --gpu-usd-per-hour <RunPod 시간당 요금> --outdir results/
python eval/tatqa_eval.py --gold_path data/tatdqa_dataset_dev.json --pred_path results/pred_C.json
```

- `results/summary.json`: 조건별 EM, F1, 답 유형별 EM, 평균 토큰, 평균 시간(OCR 포함), 1천 문항당 비용
- `results/disagreements.csv`: 조건마다 정답 여부가 다른 문항. `category` 칸에 직접 유형을 적습니다 (예: OCR 오류, 표 구조 손실, 단위·부호·스케일, 이미지 인식 실패).

`evaluate.py`의 기본 채점: 숫자는 스케일(thousand/million/billion)을 곱한 값을 소수 둘째 자리에서 비교하고, 퍼센트는 따로 취급하며, 텍스트 답도 스케일이 같아야 정답입니다(TAT-QA 방식을 따른 규칙). `MMQA_REL_TOL=0.01`을 주면 상대오차 1% 허용 점수를 참고용으로 냅니다. `--strict`는 JSON 답만 읽습니다. `scripts/analyze_kaggle.py`는 세 방식 점수, 조건별 정답 패턴, 단위만 틀린 답 수, 지연, 조건끼리 갈린 문항 목록을 한 번에 냅니다.

## 결과 (150문항, Qwen2.5-VL-7B 4bit, Kaggle T4 x2)

| 조건 | EM | F1 | 문항당 시간 | 입력 토큰 |
|---|---|---|---|---|
| A 데이터셋 텍스트 | 0.520 | 0.591 | 18.9초 | 1,067 |
| B Tesseract OCR | 0.433 | 0.501 | 20.3초 | 1,071 |
| C 페이지 이미지 | 0.427 | 0.519 | 20.9초 | 1,212 |

- 이미지 직접 입력(C)은 OCR 파이프라인(B)과 EM이 거의 같고, 둘 다 깨끗한 텍스트보다 약 9%p 낮습니다.
- 조건끼리 결과가 갈린 42문항의 오류 63건 중 26건이 단위(thousand/million) 오류, OCR 숫자 손상 8건, 이미지 숫자 오인 8건, 계산 8건, 답 범위 7건, 부호 3건, 표 행 혼동 2건입니다.
- 1천 문항 추정 비용(같은 속도 가정, RunPod L4 $0.69/h): A $3.62, B $3.89, C $4.00.
- 자세한 표와 채점 버전별 비교: `RESULTS_150q.md`

## 3단계: LoRA SFT·DPO (Qwen2.5-VL-3B, 페이지 이미지 조건, Kaggle T4 x2)

같은 150문항에서 학습 전후를 비교했습니다. 선호 데이터는 테스트 문서와 겹치지 않는 dev 문항에서 모델이 직접 낸 답으로 만들었습니다.

- 1차 (12/25~26): EM 0.347 → 0.213으로 떨어졌습니다 (맞음→틀림 30, 틀림→맞음 10, McNemar p = 0.0022).
- 원인 1: 느슨한 채점으로 고른 "정답" 중 단위를 답 문자열에 넣고 `scale` 칸을 비운 답이 섞여, 단위 쌍이 "scale을 비워라"를 가르쳤습니다. 학습 후 단위가 있는 83문항 중 74문항에서 `scale`을 비웠습니다 (학습 전 16).
- 원인 2: 풀이가 사라졌습니다. 맨 JSON만 내는 답이 21개에서 93개로 늘고, 계산 문항 EM이 0.297 → 0.125로 떨어졌습니다.
- 2차 (12/26): 정답 쌍을 엄격하게 고르고(`--strict-chosen`), 정답 답변의 NLL 항을 더했습니다(`--sft-weight 0.5`, RPO 방식). EM 0.347 → 0.307로 하락 폭은 줄었지만(맞음→틀림 14, 틀림→맞음 8, p = 0.29, 유의하지 않음) 개선은 없었습니다. 계산 문항 0.297 → 0.219.
- 3차 (12/27~28): train 문항을 더해 827문항에서 정답 답변 340개로 SFT, 이어서 500쌍으로 DPO(참조 모델 = SFT). 실행 전에 정한 규칙대로 별도 dev 문항 EM으로 SFT+DPO를 골랐습니다. 시험 EM 0.347 → 0.373(+2.7%p, 틀림→맞음 18, 맞음→틀림 14, p = 0.60, 유의하지 않음), 계산 문항 0.297 → 0.328. 처음으로 학습 전보다 낮아지지 않았습니다. 선택용 dev 문항은 계획한 60개가 아니라 조건을 만족하는 36개뿐이었습니다.
- 자세한 표: `RESULTS_DPO.md`
- 실행: `scripts/kaggle_dpo_driver.py`(1차), `scripts/kaggle_dpo_v2_driver.py`(2차), `scripts/kaggle_dpo_v3a_driver.py`·`kaggle_dpo_v3b_driver.py`(3차), 원인 분석 `scripts/analyze_dpo_failure.py`

## 기록해 둘 설정

이미지 해상도(`--dpi`, 기본 144)와 Qwen 프로세서의 `max_pixels`는 이미지 토큰 수와 비용을 바꾸므로 결과표에 함께 적습니다.
