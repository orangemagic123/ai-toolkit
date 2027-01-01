# Anima용 TopKLoRA 학습

Anima와 Anima-2.9B 작업에서 사용할 수 있다. 기존 작업의 네트워크 종류와 학습 설정은 그대로 유지된다. 이 기능을 시험하려면 새로운 작업 이름을 쓴다. 같은 이름의 기존 작업은 ai-toolkit이 이전 체크포인트를 자동으로 찾을 수 있다.

## 시작하기

1. New Job에서 Model Architecture를 Anima 또는 Anima-2.9B로 선택한다.
2. Target 카드의 Target Type에서 **LoKr + TopKLoRA** 또는 **TopKLoRA**를 선택한다.
3. 새로 나타나는 **TopKLoRA · 토큰별 특징 선택** 카드에서 적용 범위와 K를 정한다. 위쪽 두 버튼을 누르면 카드 안의 값 전체가 프리셋으로 돌아간다.
4. 기존 LoKr 작업을 복제해 비교할 때는 LoKr Factor와 Use DoRA · LoKr를 확인한다. 기존 LoKr의 설정은 유지된다. 일반 LoRA에서 혼합형으로 처음 바꾸면 DoRA를 켜고 기존에 양수인 Factor가 없으면 4를 사용한다.
5. 데이터, 캡션, 해상도, 스텝, 학습률, EMA와 Anima Loop는 별도 설정이다. 첫 비교에서는 기존 조건을 유지하고 루프는 비활성화하는 편이 결과를 해석하기 쉽다. 저장 후 작업을 시작하면 로그에 TopKLoRA 투영 수, LoKr 수, 현재 K가 표시된다.
6. 28블록 Anima Base에서 [RS 4종](./anima-topk-rs-ko.md)을 쓰려면 **Anima · 학습 가속 → RS 4종 켜기**를 누른다. 혼합형에서는 **Use DoRA · LoKr**도 켠다. Anima Loop의 블록별 반복과 구간 전체 반복 모두 지원한다.

| Target Type | 선택한 Linear | 나머지 학습 대상 | Base에서 V 기본값으로 확인한 크기 |
| --- | --- | --- | --- |
| LoKr + TopKLoRA | TopKLoRA | LoKr와 선택한 경우 DoRA | 약 248 MiB |
| TopKLoRA | TopKLoRA | 고정 | 약 21 MiB |

크기는 BF16으로 저장한 Anima Base v1.0에서 Transformer Only 사용, 레이어 제외 없음, Rank 128, 혼합형의 LoKr Full Rank 및 Factor 4, DoRA 사용 기준이다. GPU 메모리 사용량은 이보다 크다. GUI의 용량 표시는 TopKLoRA 부분만 계산한다.

## 기본 설정과 대조 실험

같은 데이터로 학습한 LoKr + DoRA를 기준으로 두고, 실험군에서 Cross-Attention의 V만 TopKLoRA로 바꾼다. 캡션, 반복 횟수, 학습률, 샘플러는 동일하게 유지한다. 같은 시드로 피사체, 화풍, 의상 태그를 하나씩 바꿔 가며 재현성과 프롬프트 반응성을 비교한다. TopKLoRA에는 특정 특징을 캐릭터나 화풍에 할당하는 손실 항이 없다.

| 설정 | 기본값과 의미 |
| --- | --- |
| 적용 레이어 | `cross_v`는 각 블록의 텍스트 교차 주의 V에만 적용한다. Base는 28개, 2.9B 미리보기는 40개다. |
| Rank, Alpha | 128개 후보에서 토큰마다 상위 K개를 선택한다. Alpha를 비우면 Rank와 같아져 배율 Alpha / Rank가 1이다. |
| 초기 K, 최종 K | 64 → 16이다. 항상 1 ≤ 최종 K ≤ 초기 K ≤ Rank다. ReLU로 0이 되는 특징이 있어 실제 활성 수는 K보다 적을 수 있다. |
| K 감소 구간 | 전체 스텝의 처음 10%에서 선형으로 감소한다. 0% 또는 같은 K를 지정하면 처음부터 고정한다. |
| 활성화 함수 | ReLU → Top-K가 기본이다. Linear는 음수도 그대로 두고 값이 큰 순서로 선택한다. |
| 역전파 | STE는 선택 경로에도 근사 기울기를 전달한다. Hard는 선택된 경로만 미분한다. 순전파와 추론에서는 모두 실제 상위 K를 사용한다. |
| STE 온도 | 기본값 1이다. 작아질수록 역전파에 쓰는 소프트맥스가 큰 값에 집중된다. 추론에 영향을 주지 않는다. |

다른 범위로는 `cross_kv`, `cross_attention`, `attention`(Self + Cross), `attn_mlp`(Self + Cross + MLP), `all_linear`(단독형 전용)가 있다. Target의 Transformer Only와 Exclude Layers가 먼저 적용된다. 혼합형은 양쪽에 각각 1개 이상의 적용 대상이 남아야 한다. 텍스트 인코더 학습, NoRA, 전체 가중치 덮어쓰기와 병합 저장은 함께 사용하지 않는다.

에포크로 지정하면 ai-toolkit이 데이터로더에서 총 학습 스텝을 확정한 뒤 K를 계산한다. 총 29,400스텝이면 0스텝에서 64, 1,470스텝에서 40, 2,940스텝부터 16이다. 한 스텝 내에서 루프 통과나 그래디언트 체크포인팅으로 순전파가 반복되어도 K는 바뀌지 않는다. 데이터 반복 횟수는 바꾸지 않는다.

## Anima Loop와 함께 쓰기

**Anima Loop Training · 루프 학습**은 기본적으로 꺼져 있으며 TopKLoRA와 독립적으로 설정할 수 있다. 활성화하면 선택한 타임스텝에서 같은 블록의 가중치를 여러 번 사용한다.

- `layer`는 블록별로 반복하고 `range`는 선택한 구간 전체를 다시 통과한다. 총 통과 횟수에는 최초 1회가 포함된다.
- 블록 번호는 0부터 시작한다. 기본 범위 10~17은 양 끝을 포함한다. 학습 적용 확률과 반복 강도를 별도로 조절할 수 있다.
- 적용 구간은 샘플링 진행률 또는 타임스텝으로 지정한다. 이 구간은 학습 스텝에 따라 바뀌는 K 감소 구간과 별개다.
- 샘플에도 반복을 적용하려면 `train.anima_loop.apply_to_samples`를 켠다. 저장한 어댑터는 외부 추론기의 반복 동작을 자동으로 켜지 않는다.
- 루프를 사용할 때는 트랜스포머 레이어 오프로딩을 끈다. 모델을 컴파일한다면 블록 단위 컴파일을 사용한다.

## Advanced 설정 예시

아래는 기존 Anima 작업의 `config.process[0].network`에 해당하는 부분이다. 전체 학습 파일로 실행하는 예시는 아니다.

```yaml
network:
  type: lokr
  use_dora: true
  lokr_full_rank: true
  lokr_factor: 4
  transformer_only: true
  topk_lora:
    target: cross_v
    rank: 128
    alpha: null
    k_start: 64
    k: 16
    anneal_fraction: 0.1
    activation: relu
    gradient: ste
    temperature: 1.0
```

단독형은 `type: topklora`, `use_dora: false`로 변경한다. 고정 K는 `k_start`와 `k`를 모두 16으로 쓰고 `anneal_fraction: 0`으로 설정한다. GUI의 10%는 YAML에서 0.1이다. 일반 LoKr로 돌아가려면 `type: lokr`에서 `topk_lora` 항목 전체를 제거하고 새 작업 이름을 사용한다.

## 저장, 이어 학습과 생성

- 단독형과 혼합형 모두 어댑터 하나를 `.safetensors`로 저장한다. `aitk_topklora.manifest`에 설정, 저장 당시 K, 텐서 개수와 형식 버전을 기록한다. 최종 K 도달 전 체크포인트도 저장 당시의 K로 추론할 수 있다.
- 이어서 학습할 때는 네트워크 종류, Rank, Alpha, 활성화, 적용 레이어, 제외 항목, LoKr와 DoRA 설정을 일치시킨다. 재개 스텝과 전체 기간으로 K를 다시 계산하므로 같은 궤적을 원하면 총 스텝과 감소 구간도 유지한다.
- 현재 패치를 적용한 **ai-toolkit → Generate**에서 같은 베이스에 파일을 불러오고 **Merge into weights를 끈다**. 이 상태가 Hook 모드다. 학습 중 샘플 생성은 별도 파일을 로드할 필요가 없다.
- 각 입력 토큰에 따라 켜지는 특징이 달라 정적 병합을 지원하지 않는다. **ComfyUI 기본 Load LoRA와 일반 PEFT 로더로는 재현할 수 없다.** 혼합형에서도 LoKr 일부만 적용되는 사고를 피하기 위해 전체 파일에 전용 키를 사용한다. 파일 이름을 바꾸거나 키의 접두어를 제거해도 Top-K 연산은 생기지 않는다.
- K는 활성 수를 제한한다. A와 B는 전체 행렬로 저장·계산하므로 K를 1/4로 줄여도 파일 크기나 시간이 그 비율로 줄어들지 않는다.

## 구현 근거와 범위

[TopKLoRA 논문](https://openreview.net/pdf?id=W5THmsfVJw)과 [Masiak 등의 논문 식 1 및 부록 B](https://arxiv.org/html/2610.32866v1#A2)를 참고했다. 입력마다 ReLU를 거친 중간 특징에 하드 마스크를 곱하고, STE의 근사 마스크로 K × softmax(z / 온도)를 사용한다. 부록 B에 설명한 고정 K와 온도 1에 맞추려면 **V · 고정 K 16**을 선택한다. Anima의 V 선택, LoKr 혼합과 64 → 16 일정은 이미지 학습을 위한 실험 설정이다. 화질 개선 여부는 데이터셋별로 검증해야 한다.
