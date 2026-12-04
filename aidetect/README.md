# AI 이미지 탐지 실험 — Apple Silicon 스모크 테스트 (2026-12-04)

계층형 하이브리드 탐지 파이프라인(C2PA → 전처리 → 앙상블 → 3단계 판정) 설계안을 Mac mini (M4 Pro, 64GB, MPS)에서 1~2단계(환경 + 모델별 스모크 테스트)까지 돌려본 기록.

## 설치 / 실행

```bash
cd aidetect
./setup.sh            # uv venv(.venv, Python 3.12) + 의존성 + 모델 3종 다운로드 (+ TruFor: ./setup.sh --trufor)
.venv/bin/python fetch_samples.py samples --n 30
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python smoke.py samples --device mps --out results/results_mps.jsonl
.venv/bin/python evaluate.py results/results_mps.jsonl
.venv/bin/python trufor_run.py samples/openfake_core --device mps
```

- 모델은 `aidetect/models/`, TruFor는 `aidetect/trufor/`에 받는다 (둘 다 git 제외). 실행 시 SigLIP2·DINOv2 백본이 HF 캐시에 추가로 받아진다(약 3.5GB).
- 확인 환경: Python 3.12, torch 2.15, transformers 5.25, c2pa-python 0.39, macOS 26 / M4 Pro.

| 파일 | 역할 |
|---|---|
| `detectors.py` | Stage 1 C2PA, Stage 2 휴리스틱(born-digital, JPEG 품질), Stage 3 모델 3종 래퍼, Stage 4 가이드 융합식/3단계 판정 |
| `fetch_samples.py` | OpenFake test(core/reddit) 샘플 + c2pa-rs 픽스처 + 합성 UI 이미지 수집 |
| `smoke.py` | 폴더 전체 추론, 점수·판정·지연시간 출력 (`results/*.jsonl`) |
| `evaluate.py` | AUC, 임계값별 TPR/FPR, 판정 분포 |
| `trufor_run.py` | TruFor 무결성 점수 + 히트맵 PNG (MPS) |

## 결과 (샘플 64장: AI 41 / 실제 19 / 합성 UI 4, + C2PA 4)

> ⚠️ 샘플이 작고, OpenFake는 Smaug·Bombek1의 **학습 출처**라 수치는 낙관적이다. 경향 파악용.

| 모델 | AUC | @0.5 TPR | @0.5 FPR |
|---|---|---|---|
| Smaug | **0.973** | 0.66 | 0.00 |
| SigLIP2+DINOv2 | 0.932 | 0.83 | 0.04 |
| Ateeqq (경량) | 0.929 | 0.88 | 0.09 |
| 가이드 융합식 (0.65/0.35, ≥0.75) | 0.957 | 0.59 | 0.00 |
| 3모델 평균 (≥0.75) | **0.992** | 0.61 | 0.00 |

가이드 3단계 판정 분포: AI → AI_GENERATED 24 / UNCERTAIN 11 / REAL 6, 실제 → REAL 18 / UNCERTAIN 1, UI → REAL 4.

지연시간 (ms/이미지, median):

| | MPS | CPU |
|---|---|---|
| C2PA | 0.3 | 1.6 |
| Smaug (3크롭) | 419 | 748 |
| SigLIP2+DINOv2 | 254 | 2,974 |
| Ateeqq | 15 | 32 |
| TruFor (720p~2K) | 500~2,900 | — |

MPS에 3모델 동시 적재 시 5.4GB.

## 관찰

1. **오탐은 거의 없고 미탐이 많다.** 융합 후 FPR 0%지만 AI recall 59%. 특히 Reddit 유입 AI(재압축/스크린샷)는 26장 중 14장만 AI 판정.
2. **Smaug는 확신이 극단적이다** (0.00x 또는 0.99x). 맞으면 강하지만 놓친 AI 이미지도 0.00x로 내놔서, 0.65 가중치를 주면 SigLIP 쪽 신호(0.8~0.97)가 묻힌다. → 가이드 융합식보다 평균/로지스틱 보정이 유리해 보임 (3모델 평균 AUC 0.992).
3. **모델 간 불일치가 잦다**: |A−B|≥0.3 이 64장 중 25장. 가이드의 "불일치 → 정밀분석 큐" 규칙은 그대로 쓰면 큐가 40%까지 찬다.
4. **Ateeqq는 C2PA 픽스처(실사진)를 0.999로 오탐** 등 단독으로 쓰기엔 불안하다. 1차 필터로 쓰려면 "AI 아님"을 걸러내는 쪽이 아니라 보조 신호로만.
5. **합성 UI 이미지는 3모델 모두 REAL** (Smaug 0.001). 다만 휴리스틱 `born_digital_warning`이 이 4장을 잡지 못함 → 임계값(flat_ratio>0.45 등) 조정 필요.
6. **C2PA**: c2pa-rs 테스트 픽스처는 전부 `signingCredential.untrusted`로 Fast Path에 안 탔다(정상). 실제 OpenAI/Adobe 서명을 "valid"로 받으려면 **C2PA trust list(신뢰 앵커)를 Settings에 넣어야 함** — 안 넣으면 실서비스에서도 untrusted 로 떨어질 가능성 높음. 다음 단계에서 확인.
7. **TruFor**는 조작 영역 탐지기라 전체 생성 이미지 판별엔 부적합 (veo-3 두 장이 0.07 / 0.86). 가이드대로 비동기·부분조작 용도로만.

## 호환성 메모

- transformers 5에서 `SiglipVisionModel` 내부 `vision_model.` 래퍼가 없어져 Bombek1 가중치 키를 리매핑함 (`detectors.py`).
- Bombek1·TruFor 체크포인트는 pickle 이지만 pickletools로 확인한 결과 텐서/numpy 타입뿐 → `weights_only=True` + safe_globals 로 로드.
- TruFor는 원래 Linux/CUDA/py3.7 conda 환경용이지만 추론부는 yacs·timm·matplotlib 만으로 MPS에서 동작.

## 다음 단계 (3단계 평가셋)

- 실제 서비스형 데이터: 폰 원본, 카톡/인스타 재압축본, UI 스크린샷, 보정 사진 — 각 100장+ (학습 출처와 겹치지 않는 것)
- AI: 최근 생성기(나노바나나 Pro, GPT-Image, MJ7, FLUX.2 등) + 그걸 SNS 재압축한 버전
- 융합 방식 비교(가이드식 / 평균 / 로지스틱 스태킹) + FPR 1~3% 고정 임계값 산출
- C2PA trust list 적용 후 실제 C2PA 이미지(ChatGPT·Firefly 원본)로 Fast Path 검증
