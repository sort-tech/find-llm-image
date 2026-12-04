# find-llm-image

AI 생성 이미지 탐지 파이프라인 연구용 저장소.

- [docs/ai_image_detection_design_guide.md](docs/ai_image_detection_design_guide.md) — 탐지 파이프라인 설계 가이드
- [aidetect/](aidetect/) — 계층형 하이브리드 탐지 파이프라인(C2PA → 전처리/라우팅 → 앙상블 추론 → 보정·3단계 판정) 프로토타입과 Apple Silicon(MPS) 스모크 테스트 결과

## 사용 모델 / 라이선스

| 구성 | 출처 | 라이선스 |
|---|---|---|
| C2PA 검증 | contentauth/c2pa-python | Apache-2.0 / MIT |
| Smaug AI Image Detector | abacusai (HF) | Apache-2.0 |
| SigLIP2 + DINOv2 | Bombek1 (HF) | MIT |
| ai-vs-human-image-detector | Ateeqq (HF) | Apache-2.0 |
| TruFor (선택) | grip-unina | 비상업 연구용 — 이 저장소에 포함하지 않으며 `setup.sh --trufor`로 원본에서 받음 |

모델 가중치·샘플 이미지는 저장소에 포함하지 않는다.
