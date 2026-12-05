# Transformer LM - PyTorch 기반 언어 모델

> Attention 구현에서 시작해 Transformer 언어 모델과 학습 과정으로 확장한다.

## Project Overview

앞선 토큰을 바탕으로 다음 토큰을 예측하는 decoder-only Transformer를 PyTorch로 구현하는 프로젝트이다. Attention, 언어 모델, 학습 파이프라인의 세 단계로 개발한다.

---

## Milestone 1 · Attention

`starter/attention.py`에 causal multi-head self-attention을 구현했다. Softmax와 attention 연산을 직접 작성하고, causal mask와 RoPE를 결합했다.

| Component | Implementation |
| --- | --- |
| Stable Softmax | 지정한 축의 최댓값을 빼 지수 계산의 오버플로 방지 |
| Scaled Dot-Product Attention | Query와 key의 내적을 스케일링하고 value의 가중합 계산 |
| Causal Mask | 각 query가 현재와 이전 위치의 key만 참조하도록 제한 |
| Rotary Position Embedding | Query와 key의 인접 채널 쌍을 위치에 따라 회전시켜 상대적 위치 정보 반영 |
| Multi-Head Self-Attention | Q·K·V를 여러 head로 나누고, head별 attention 결과를 출력 projection으로 결합 |

공개 테스트 9개를 모두 통과했다. 테스트는 softmax의 수치적 안정성, attention 계산 결과, RoPE의 노름 보존과 상대 위치 성질, 출력의 인과성 등을 확인한다.

```bash
python -m pytest tests/test_m1_attention.py -q
```

---

## Milestone 2 · Language Model

`starter/transformer.py`에 decoder-only Transformer 언어 모델을 구현했다. 앞서 구현한 attention을 pre-norm 블록으로 구성하고, 토큰 임베딩부터 어휘별 점수 출력까지 연결했다. 입력 임베딩과 출력 projection은 별도의 가중치를 사용한다.

| Component | Implementation |
| --- | --- |
| RMSNorm | 마지막 차원의 제곱 평균을 이용해 fp32로 정규화하고 학습 가능한 가중치 적용 |
| SwiGLU | SiLU를 적용한 gate와 별도 선형 변환 결과를 원소별로 곱한 뒤 출력 차원으로 변환 |
| Transformer Block | Attention과 FFN 각각에 pre-norm과 residual 연결 적용 |
| Transformer LM | 토큰 임베딩, Transformer 블록, 최종 RMSNorm과 bias 없는 어휘 projection으로 구성 |
| Cross-Entropy | 최댓값을 뺀 log-sum-exp 방식으로 정답 토큰의 평균 손실 계산 |
| Autoregressive Generation | 마지막 위치의 logits로 다음 토큰을 선택하고 입력에 추가하는 과정을 반복 |

생성 시 temperature에 따른 샘플링과 seed 기반 재현성을 지원한다. 문맥이 설정된 길이를 넘으면 최근 `max_len`개 토큰을 사용하며, temperature가 0이면 가장 높은 점수의 토큰을 선택한다.

공개 테스트 11개를 모두 통과했다. 테스트는 정규화와 SwiGLU 계산, residual 연결, 모델 출력의 형태와 인과성, 손실의 수치적 안정성, 생성 결과의 재현성을 확인한다. 반복 시퀀스를 학습해 손실을 낮추는 테스트도 통과했다.

```bash
python -m pytest tests/test_m2_transformer.py -q
```

---

## Milestone 3 · Training

`starter/train.py`에 토크나이저와 언어 모델을 연결하는 학습 파이프라인을 구현했다. A3의 byte-level BPE로 텍스트를 토큰화하고, 다음 토큰 예측을 위한 배치 구성부터 학습·검증·체크포인트 저장까지 연결했다.

| Component | Implementation |
| --- | --- |
| Tokenization | Byte-level BPE 학습과 토큰 인코딩, 토크나이저 정보 저장 |
| Data Split | 토큰 순서를 유지한 연속 구간으로 학습·검증 데이터 분리 |
| Random-Crop Batching | 임의의 연속 구간에서 입력과 한 토큰 뒤로 이동한 정답 구성 |
| Training Loop | 제공된 AdamW, warmup·cosine 학습률 스케줄, 기울기 클리핑 적용 |
| Loss Estimation | 기울기 계산 없이 여러 배치의 평균 손실을 측정하고 기존 모델 모드 복원 |
| Checkpoint | 모델 가중치, 설정, optimizer 상태와 학습 step 저장 및 모델 복원 |
| Logging | 학습·검증 손실, 학습률과 경과 시간을 JSON으로 기록 |

CUDA 사용 가능 여부에 따라 학습 장치를 자동으로 선택한다. 반환 모델과 저장된 체크포인트의 텐서는 CPU로 옮겨 다른 환경에서도 불러올 수 있도록 구성했다.

공개 테스트 9개를 모두 통과했다. 테스트는 데이터 분리, 배치 범위와 정답 이동, 합성 데이터 학습에 따른 검증 손실 감소, 체크포인트 복원, 손실 측정의 재현성과 로그 파일 생성을 확인한다.

```bash
python -m pytest tests/test_m3_train.py -q
```

---

## Leaderboard · Training Results

Milestone 3에서 구현한 학습 파이프라인을 사용해 약 1,495만 파라미터의
Transformer 언어 모델을 무작위 초기화부터 학습했다. TinyStories로
5,000스텝 학습한 뒤, Cosmopedia 어린이 이야기를 섞어 6,000스텝을
추가 학습했다. 어휘 크기 1,024의 byte-level BPE를 직접 학습해 사용했다.

| 제출 | 공개 리더보드 점수 |
| --- | ---: |
| 첫 제출 | 2.1395 BPB |
| 최종 제출 | 1.4464 BPB |

BPB(bits per byte)는 낮을수록 좋다.

---

## Capstone · Instruction Tuning

A4 Milestone 3에서 학습한 체크포인트를 초기 모델로 사용한다. TinyStories와 초기 모델이 생성한 이야기에 동일한 전처리를 적용해, 데이터 출처가 지시 이행률에 미치는 영향을 비교한다.

**Part 1 · 데이터 구성.** `starter/make.py`의 `make(story)`는 공식 `words()` 함수로 추출한 단어열에서 허용 목록에 처음 일치하는 단어를 찾아 `Animal: <animal>.` 프롬프트를 구성한다. 수업 지정 TinyStories 8,896편에서 프롬프트–이야기 쌍 4,000개를 추출했다. 채택률은 **45.0%**, 
공식 검사 통과율은 **100%**였으며 공개 테스트 11개를 통과했다.

**Part 2 · 실험 계획.** 프롬프트를 입력 문맥으로 사용하고, 이야기와 종료 토큰에 해당하는 타깃만 교차 엔트로피에 포함한다. 데이터 출처, 예제 수(1,000·4,000), 시드(0·1)를 조합한 8개 조건에서 공통 프롬프트 200개의 지시 이행률과 미세조정 전후 BPB를 비교한다. KV 캐시는 temperature 0에서 출력 일치 여부와 생성 길이별 실행 시간을 측정한다.

---

## Getting Started

Python 가상환경에서 의존성을 설치한다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch pytest numpy
```