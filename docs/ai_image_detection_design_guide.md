# AI 생성 이미지 탐지 시스템 설계 가이드

본 문서는 오픈소스 생태계(GitHub, Hugging Face)의 검증된 모델과 C2PA 표준을 조합하여, 실무 환경에서 오탐(False Positive)을 최소화하고 최신 생성 모델 변화에 유연하게 대응할 수 있는 **계층형 하이브리드 AI 이미지 탐지 파이프라인** 설계를 정의합니다.

---

## 1. 설계 목표 및 핵심 원칙

단일 비전 분류 모델만으로는 실제 서비스 트래픽(SNS 재압축, 크롭, UI 스크린샷, 신규 생성기 출시)을 안정적으로 처리할 수 없습니다. 본 아키텍처는 다음 4가지 원칙을 따릅니다.

1. **결정론적 검증 우선 (Fast Path)**: 암호화 출처 서명(C2PA)이 존재하면 확률적 추론을 생략하고 즉시 판정합니다.
2. **고주파 아티팩트 보존**: 입력 이미지를 강제 축소(예: 224×224 리사이즈)하지 않고 원본 해상도 기반 멀티 크롭을 사용합니다.
3. **도메인 분리 및 앙상블**: 자연 사진과 디지털 그래픽(UI 스크린샷, 다이어그램)을 구분하고, 서로 다른 백본을 결합해 압축·열화 내성을 확보합니다.
4. **3단계 신뢰도 판정**: 경계 구간을 억지로 이진 분류하지 않고 `REAL`, `UNCERTAIN`, `AI_GENERATED` 3단계와 개별 근거 신호를 함께 반환합니다.

---

## 2. 시스템 아키텍처

```mermaid
flowchart LR
    A["입력 이미지<br/>(원본 · EXIF)"] --> B["Stage 1: C2PA 서명 검증<br/>(c2pa-python)"]
    B -- "유효 서명 존재 (Fast Path)" --> F["Stage 4: 판정 리포트<br/>(점수 · 근거 JSON)"]
    B -- "서명 없음 / 훼손" --> C["Stage 2: 전처리 · 라우팅<br/>(네이티브 크롭 · 도메인 분기)"]
    C --> D["Stage 3: 앙상블 AI 추론<br/>(Smaug + SigLIP2/DINOv2)"]
    D --> E["점수 보정 · 가중 융합<br/>(3단계 신뢰도 산출)"]
    E --> F
    E -. "부분 조작 의심 시 (비동기)" .-> G["포렌식 로컬라이제이션<br/>(TruFor 히트맵)"]
```

---

## 3. 권장 오픈소스 스택 및 모델 선정

| 계층 | 오픈소스 / 모델 | 역할 | 선정 근거 및 주의사항 |
| :--- | :--- | :--- | :--- |
| 출처 검증 | [contentauth/c2pa-python](https://github.com/contentauth/c2pa-python) ([c2pa-rs](https://github.com/contentauth/c2pa-rs)) | C2PA Content Credentials 서명 검증 | Apache-2.0/MIT 라이선스. OpenAI, Firefly, Google 등 C2PA 지원 원본을 10ms 이내 확정 판별 |
| 메인 추론 | [abacusai/Smaug-AI-Image-Detector](https://huggingface.co/abacusai/Smaug-AI-Image-Detector) | 최신 생성기 대응 주력 분류기 | EmbeddingGemma-2 비전 전용(439M). OpenFake Reddit 0.973 AUC, FLUX.2·Midjourney 7 등 최신 모델 대응, ~1GB VRAM/CPU 구동 |
| 보조 추론 | [Bombek1/ai-image-detector-siglip-dinov2](https://huggingface.co/Bombek1/ai-image-detector-siglip-dinov2) | 압축·블러·노이즈 열화 보완 | SigLIP2 + DINOv2 듀얼 인코더 LoRA. 클린 vs 열화 이미지 간 성능 편차가 매우 작음 |
| 일반화 대안 | [WisconsinAIVision/UniversalFakeDetect](https://github.com/WisconsinAIVision/UniversalFakeDetect) | 미학습 생성기 계열 일반화 | Frozen CLIP ViT-L/14 + 선형 분류기. 신규 생성 모델 출현 시 안전망 역할 |
| 경량 필터 | [Ateeqq/ai-vs-human-image-detector](https://huggingface.co/Ateeqq/ai-vs-human-image-detector) | 저지연 1차 필터링 (선택) | SigLIP2 기반 92.9M 파라미터(~372MB). 트래픽이 큰 환경에서 고비용 추론 전 1차 선별용 |
| 통합 래퍼 | [lynote-ai/ai-image-detector](https://github.com/lynote-ai/ai-image-detector) | CLI/API 하이브리드 레퍼런스 | Hugging Face 모델과 UniversalFakeDetect를 조합하는 프로토타입 구축에 적합 |
| 정밀 분석 | [grip-unina/TruFor](https://github.com/grip-unina/TruFor) | 부분 조작 영역 히트맵 (선택) | RGB + Noiseprint++ 기반 픽셀 단위 로컬라이제이션. **비상업적 라이선스**이므로 상용 도입 시 별도 라이선스 검토 필요 |

---

## 4. 단계별 상세 설계

### Stage 1: C2PA 및 메타데이터 검증 (Fast Path)
- **처리 흐름**: 업로드 직후 바이너리 스트림에서 C2PA 매니페스트, EXIF, PNG `tEXt`/`iTXt` 청크를 파싱합니다.
- **판정 규칙**:
  - 유효한 C2PA 서명 내 `c2pa.actions`에 `c2pa.created` 또는 AI 생성 도구가 명시된 경우 즉시 `AI_GENERATED` (`confidence: 0.99`, `source: "c2pa_manifest"`) 반환.
  - 신뢰할 수 있는 카메라 제조사(Leica, Sony 등)의 원본 C2PA 서명이 무결하게 검증된 경우 `REAL` 반환.
  - SNS 재업로드 등으로 메타데이터가 제거되었거나 서명이 깨진 경우 Stage 2로 전달.

### Stage 2: 입력 전처리 및 도메인 라우팅
- **네이티브 해상도 멀티 크롭**:
  - 전체 이미지를 강제 다운샘플링하지 않고 원본 해상도에서 중앙 및 4분면(또는 3개 영역) 528×528 패치를 추출합니다.
  - 패치별 추론 점수를 평균(또는 상위 2개 패치 가중 평균)하여 국소적 합성 흔적을 보존합니다.
- **Born-Digital(디지털 그래픽) 감지**:
  - [Hugging Face 오탐 벤치마크](https://huggingface.co/blog/wiltodelta/ai-image-detector-false-positives-benchmark)에서 확인되듯, 일반 비전 백본은 UI 스크린샷·차트·텍스트 카드에서 오탐률이 급증합니다.
  - 단색 영역 비율, 급격한 직선 엣지 밀도, OCR 텍스트 면적 비율을 계산해 `born_digital_warning: true` 플래그를 부여하고, Stage 4에서 AI 판정 임계값을 상향 조정합니다.

### Stage 3: 하이브리드 앙상블 추론 계층
- **동기 병렬 추론**:
  - **Model A (메인)**: `Smaug-AI-Image-Detector` — 최신 Diffusion/Autoregressive 생성기 탐지 담당.
  - **Model B (보조)**: `SigLIP2 + DINOv2` 앙상블 — JPEG 재압축, 리사이즈, 블러가 적용된 SNS 유입 이미지 보강.
- **비동기 정밀 분석 (옵션)**:
  - Model A와 Model B의 점수 편차가 크거나(`|score_A - score_B| >= 0.30`), `UNCERTAIN` 구간에 해당하는 고중요도 요청은 별도 큐로 전달해 포렌식 로컬라이제이션(조작 영역 탐지)을 수행합니다.

### Stage 4: 점수 보정(Calibration) 및 정책 판정
- **가중 융합 공식 (초기 기본값)**:
  - 일반 사진: $S_{\text{final}} = 0.65 \cdot S_{\text{Smaug}} + 0.35 \cdot S_{\text{SigLIP2+DINOv2}}$
  - 압축/저해상도 이미지(파일 크기 대비 해상도 낮음 또는 JPEG Quality < 75): $S_{\text{final}} = 0.45 \cdot S_{\text{Smaug}} + 0.55 \cdot S_{\text{SigLIP2+DINOv2}}$
- **온도 스케일링(Temperature Scaling)**: 자체 검증셋으로 로짓을 보정해 출력값이 실제 사후 확률과 일치하도록 맞춥니다.
- **3단계 판정 정책**:
  - `AI_GENERATED`: $S_{\text{final}} \ge 0.75$ (단, `born_digital_warning` 시 $\ge 0.88$) → AI 라벨 표시 또는 정책 조치
  - `UNCERTAIN`: $0.35 \le S_{\text{final}} < 0.75$ → 자동 차단 금지, 검수 큐 전달 또는 안내 문구만 표출
  - `REAL`: $S_{\text{final}} < 0.35$ → 정상 통과

---

## 5. API 인터페이스 명세

### Request (`POST /v1/detect/image`)
- `Content-Type`: `multipart/form-data` 또는 사전 서명된 이미지 URL (`application/json`)
- 주요 옵션: `include_localization` (boolean, 기본 `false`), `strict_mode` (boolean, 기본 `false`)

### Response (`200 OK`)
```json
{
  "request_id": "req_01J...",
  "verdict": "AI_GENERATED",
  "confidence": 0.91,
  "fast_path": false,
  "signals": {
    "c2pa": {
      "present": false,
      "valid": false,
      "generator": null
    },
    "models": {
      "smaug_v1": 0.94,
      "siglip_dinov2": 0.86
    },
    "heuristics": {
      "born_digital_warning": false,
      "estimated_jpeg_quality": 88,
      "native_crops_used": 3
    }
  },
  "policy_action": "flag_for_disclosure",
  "latency_ms": 184
}
```

### 장애 및 타임아웃 정책
- 모델 워커 1개가 타임아웃(예: 1,500ms 초과)되면 정상 응답한 단일 모델 점수로 폴백하되 `degraded: true`를 명시하고 임계값을 보수적으로 적용합니다.

---

## 6. 인프라 및 배포 아키텍처

| 컴포넌트 | 권장 기술 스택 | 운영 포인트 |
| :--- | :--- | :--- |
| API Gateway / Fast Path | FastAPI (Python 3.11+) + `c2pa-python` | CPU 인스턴스에서 수평 확장. C2PA 검증 및 입력 유효성(용량, MIME, 해상도) 처리 |
| 추론 서빙 엔진 | NVIDIA Triton Inference Server 또는 ONNX Runtime | Dynamic Batching 활성화(최대 대기 10~20ms)로 GPU 활용률 극대화, `bfloat16`/`FP16` 양자화 적용 |
| 비동기 워커 | Redis + Celery (또는 Kafka) | 대용량 배치 스캔 및 포렌식 로컬라이제이션 분리 |
| 하드웨어 사양 | NVIDIA L4 / T4 (16GB VRAM) 1대 기준 | Smaug(439M, ~1GB) + SigLIP2/DINOv2(~1.5GB) 동시 적재 가능. 소규모/로컬 환경은 GGUF/ONNX로 CPU 구동 가능 |

---

## 7. 운영, 평가 및 드리프트 대응 체크리스트

1. **오탐률(FPR) 중심의 평가셋 구축**:
   - 서비스 실제 유입 데이터(스마트폰 원본, SNS 재압축 사진, UI 스크린샷, 포토샵 보정 사진)를 최소 1,000장 이상 수집해 **실제 이미지 오탐률(FPR) 1~3% 이하**가 되도록 임계값을 고정합니다.
2. **신규 생성기 모니터링**:
   - 새로운 주력 생성 모델이 출시될 때마다 100~200장의 블라인드 테스트셋을 추가해 모델별 Recall 하락 여부를 점검합니다.
3. **인간 검수 피드백 루프**:
   - `UNCERTAIN` 구간 및 사용자 이의 제기 이미지를 주기적으로 수집해 LoRA 어댑터 미세 조정 또는 앙상블 가중치 재보정에 활용합니다.
4. **프라이버시 및 보안**:
   - 판정 완료 후 원본 이미지는 메모리에서 즉시 폐기하고, 감사 로그에는 SHA-256 해시와 점수 벡터만 보관합니다.
