# Anima · Krea 2 · MOSS-Image의 LPL 학습

LPL(Latent Perceptual Loss)은 모델이 예측한 깨끗한 잠재값과 학습 이미지의 잠재값을 고정된 VAE 디코더에 넣고, 다섯 깊이에서 특징을 비교해 기존 손실에 더합니다. 머리카락, 옷감, 선의 질감처럼 작은 차이를 더 잘 학습할지 실험할 때 쓰는 옵션입니다. 기본값은 꺼짐입니다. 켜면 추가 연산과 VRAM이 필요합니다.

## GUI에서 켜기

1. 학습 작업에서 **Anima**, **Krea 2**, **MOSS-Image** 중 하나를 고릅니다.
2. **루프 학습** 아래의 **LPL 잠재 지각 손실**을 켭니다. 학습 가속과 루프는 각각 독립적으로 켜거나 끌 수 있습니다.
3. 워터마크를 제외할 데이터셋에서 **Caption Format → MOSS JSON**과 **Auto Mask Watermarks**를 켭니다. 이미지와 이름이 같은 JSON에 유효한 `watermark[].box_2d` 좌표가 있어야 합니다. 좌표가 없는 이미지는 그대로 학습합니다.
4. 현재 VAE로 만든 잠재값 캐시를 사용합니다. VAE를 바꿨거나 캐시 출처가 불분명하면 새로 캐시하세요. LPL을 켠 것만으로 기존 캐시를 지울 필요는 없습니다.

| 항목 | 켰을 때의 초기값 | 의미 |
| --- | --- | --- |
| LPL 가중치 | 1.0 | anima_lora 방식의 배율입니다. 0은 꺼짐이고 0.5면 LPL 항만 절반이 됩니다. |
| 최대 시그마 | 0.5 | 0보다 크고 이 값 이하인 노이즈 수준에서만 계산합니다. 기본 스케줄에서는 0 < Timestep ≤ 500입니다. |
| 크롭 크기 | 512px | 비교할 정사각형 한 변입니다. 짧은 축은 이미지 크기에 맞춥니다. 128 이상, 16의 배수를 씁니다. |
| 이미지당 크롭 수 | 2 | 적용 대상마다 임의 위치를 이 횟수만큼 뽑아 평균합니다. 한 번에 한 크롭씩 처리합니다. |

Vast.ai에서 비용을 먼저 확인하려면 크롭 수를 1로 낮춰 보세요. VRAM이 부족하면 크롭 크기를 384px 또는 256px로 낮출 수 있습니다. 가중치를 낮추는 것만으로 연산량이 줄어들지는 않습니다. 실제 품질은 같은 데이터, 학습량, 시드와 생성 조건으로 LPL OFF/ON을 비교하세요. 원본 실험의 VAE와 사용 중인 VAE가 다르면 결과도 달라질 수 있습니다.

## Advanced 설정

기존 작업의 `config.process[].train`에 아래 네 키를 넣습니다. 데이터셋 설정은 마스킹할 항목에만 추가합니다.

```yaml
train:
  decoder_loss_weight: 1.0
  decoder_loss_sigma_max: 0.5
  decoder_loss_crop_size: 512
  decoder_loss_crops: 2

datasets:
  - folder_path: /workspace/datasets/example
    caption_format: moss_json
    caption_ext: json
    mask_watermarks: true
```

가중치를 생략하거나 0으로 설정하면 추가 디코더를 만들지 않습니다. 켜면 시작 로그의 `[LPL]`에 모델, 가중치, 시그마 상한, 크롭 설정과 RS 추가 여유량이 표시됩니다. `loss/lpl`은 데이터셋별 손실 가중치를 곱하기 전 배치 평균입니다. 해당 배치에 저노이즈 이미지가 없거나 비교 영역이 전부 가려지면 0일 수 있습니다. 저장 시 `ss_decoder_loss_weight`에 가중치를 기록합니다. 추론에서 LPL 설정이나 추가 노드는 필요 없습니다.

## 기존 옵션과 함께 쓰는 방법

- **어댑터**는 기존 LoRA, LoKr, DoRA, LoKr + DoRA, TopKLoRA, LoKr + DoRA + TopKLoRA 구성을 그대로 사용합니다. LPL은 어댑터 구조나 저장 가중치 형식을 바꾸지 않습니다.
- **루프**의 Layer/Range, Random Loop Depth, Truncated Backpropagation, Input Injection과 함께 사용할 수 있습니다. Deep Supervision은 기존 중간 손실에 적용하고 LPL은 최종 예측에 한 번만 더합니다. 예를 들어 루프가 819~1000이고 LPL 상한이 0.5라면 같은 학습에서 두 기능이 각자 다른 Timestep의 이미지에 적용됩니다.
- **Fold와 Route**는 복원된 전체 격자의 최종 예측을 비교합니다. 기존 토큰 축소 지원 범위인 Anima Base 28블록, Krea 2, MOSS-Image를 따릅니다. 40블록 Anima 2.9B에서는 LPL을 단독으로 쓸 수 있고 기존 토큰 축소 제한은 유지됩니다.
- **RS 4종**은 기존 하드웨어와 설정 조건을 따릅니다. 자동 체크포인팅은 지정한 여유 VRAM에 크롭 하나의 작업 공간 추정치를 더합니다. 이 값은 실측치나 OOM 방지 보장이 아닙니다. 셀프 어텐션 재사용, 어댑터 중간값 절약, Q/K 정규화와 RoPE 통합은 기존 DiT 경로를 유지합니다.
- **마스킹**은 기존 영역 마스크와 워터마크 마스크를 함께 사용합니다. 가중치가 0인 셀은 디코더의 양쪽 입력, 특징 오차와 예측 기울기에서 제외합니다. 마스킹은 지정 영역의 학습 신호를 제한하며 완성 이미지의 워터마크 제거를 보장하지 않습니다.
- 일반 이미지 흐름 매칭 학습의 주 예측에 적용합니다. 검증, 샘플링, 별도 guided loss와 prior 예측만 맞추는 경로에는 추가하지 않습니다. 별도 MeanFlow 손실과 동시에 켜면 설정 오류를 표시합니다.

## 구현과 출처

예측 잠재값은 `z + σ × (noise − z − v)`로 구합니다. 다섯 단계의 특징 오차에 이상치 제외, 예측 채널 분산 정규화, 크롭 가장자리 제외를 적용합니다. 크롭 평균에 `0.0042 × 가중치 / σ²`를 곱해 이미지별로 더합니다. 디코더 입력에 대한 기울기를 먼저 구해 DiT 역전파 전에 디코더 그래프를 해제합니다.

Anima와 Krea 2는 Qwen-Image VAE의 잠재값 평균과 표준편차를 되돌리고, 원본의 채널별 보정 파일을 사용합니다. MOSS-Image는 FLUX.2 VAE의 배치 정규화를 되돌린 뒤 2×2 묶음을 풀어 디코딩합니다. 이때 분산이 너무 작아지는 것을 막는 기준은 정답 크롭의 채널별 통계로 추정합니다. Qwen용 표와 채널 수가 다른 변형도 같은 방식으로 처리합니다.

[anima_lora의 구현](https://github.com/sorryhyun/anima_lora/blob/cd315fc22383d107a0a69cc03485ce74b5bfc589/library/training/decoder_loss.py)과 [보정 데이터](https://github.com/sorryhyun/anima_lora/blob/cd315fc22383d107a0a69cc03485ce74b5bfc589/networks/calibration/decoder_feat_std.safetensors)를 [MIT 라이선스](../toolkit/lpl/LICENSE.anima_lora.txt)에 따라 사용합니다. [원본 실험 기록](https://github.com/sorryhyun/anima_lora/blob/cd315fc22383d107a0a69cc03485ce74b5bfc589/docs/anima/experimental/decoder_loss.md)과 [LPL 논문](https://arxiv.org/abs/2411.04873)도 참고하세요.
