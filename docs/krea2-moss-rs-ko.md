# Krea 2와 MOSS-Image의 TopKLoRA, 루프 학습, RS 가속

기존 작업은 새 기능을 켜지 않으면 원래 경로로 실행된다. 학습 중인 작업의 네트워크 구조를 바꾸려면 다른 이름으로 새 실험을 만든다. 아래 두 예제는 단일 NVIDIA GPU를 대상으로 한 시작 설정이다. 처리 속도, VRAM 사용량, 학습 품질은 실제 대여 장비와 데이터셋에서 확인해야 한다.

| GUI 모델 | 블록 번호 | 학습 예제 | 루프 적용 시 최대 호출 수 |
| --- | --- | --- | --- |
| Krea 2 Raw, Turbo, O-Edit, O-Edit Turbo | 0~27 | [Krea 2 Raw](../config/examples/train_topklora_krea2_loop_rs_vast.yaml) | 28 → 52 |
| MOSS-Image SFT, Base, Edit, Base Edit | 0~41 | [MOSS-Image SFT](../config/examples/train_topklora_moss_image_loop_rs_vast.yaml) | 42 → 78 |

## GUI에서 시작하기

1. **Model Architecture**에서 사용할 변형을 먼저 고른다. Turbo의 학습 보조 어댑터, Edit의 참조 이미지, MOSS의 네거티브 프롬프트 분기 설정은 해당 모델의 기존 설정을 사용한다.
2. **Target Type**을 **TopKLoRA**로 설정한다. 혼합형은 **LoKr + TopKLoRA**를 선택하고 **Use DoRA · LoKr**를 켠다. 예제는 **Transformer Only**를 켜고 **Joint Attention · V**에 Rank 128, K 64 → 16, 감소 구간 10%, ReLU, STE를 쓴다.
3. **Training**에서 BF16, Native / PyTorch SDPA, Gradient Checkpointing 100%, 배치 1, 누적 1로 시작한다. **Compile Model**은 블록 단위, 기본 모드, 동적 길이를 사용한다. 어댑터 드롭아웃은 0으로 둔다. 캡션 드롭아웃은 별도 설정이다.
4. **Krea 2 · 학습 가속** 또는 **MOSS-Image · 학습 가속**을 켠다. 어텐션은 자동, RS 4종은 켜기, 남겨 둘 VRAM 목표는 4096 MiB로 시작한다. 4종 선택 표시는 요청한 항목 수다. 실제 사용 여부는 학습 로그를 확인한다.
5. **Loop Training · 루프 학습**은 필요할 때 켠다. 실험 효과를 분리해 비교하려면 먼저 루프와 이미지 토큰 축소를 끈 결과를 보관한다. 같은 시드와 프롬프트로 비교한다.

### TopKLoRA에서 선택하는 대상

두 모델은 텍스트와 이미지를 함께 처리하므로 선택한 투영은 양쪽 토큰에 모두 적용된다. 외부 YAML과의 호환성을 위해 기존 키를 쓴다.

| 대상 | YAML | Krea 2 | MOSS-Image |
| --- | --- | --- | --- |
| Joint Attention · V | `cross_v` | `attn.wv` | `proj.qkv`의 마지막 1/3 |
| Joint Attention · K + V | `cross_kv` | `attn.wk`, `attn.wv` | 마지막 2/3 |
| Joint Attention · Q + K + V | `cross_attention` | Q, K, V 세 투영 | 통합 QKV 전체 |
| Joint Attention 전체 | `attention` | QKV, 출력, 게이트 | QKV와 출력 |
| Joint Attention + MLP | `attn_mlp` | 블록 어텐션과 MLP | 블록 어텐션과 FFN |
| 모든 학습 대상 Linear | `all_linear` | 제외 규칙을 통과한 모든 Linear | 동일 |

MOSS에서 V 또는 KV만 선택하면 해당 출력 행만 학습하고 저장한다. 같은 통합 투영에 남은 Q 또는 Q·K 행은 혼합형에서도 고정된다. 나머지 학습 대상 **모듈**에 LoKr와 선택한 DoRA를 적용한다. 혼합형은 LoKr가 담당할 모듈이 하나 이상 남아 있어야 한다. MOSS SFT 예제는 기존 GUI와 같이 `layers.22.`를 어댑터 대상에서 제외하고 샘플 생성의 네거티브 분기에서 22번 블록을 건너뛴다.

새 **Joint Attention** 제외 규칙은 TopKLoRA 단독과 혼합형에만 적용한다. 기존 어댑터에 루프나 가속을 추가해도 원래의 레이어 선택 규칙을 유지한다. RS 4종의 지원 대상은 LoRA, LoKr, DoRA, LoKr + DoRA, TopKLoRA 단독, LoKr + DoRA + TopKLoRA다. LoKr + TopKLoRA 혼합형에서 RS를 쓰려면 **Use DoRA · LoKr**를 켜고 새 작업으로 시작한다.

TopKLoRA 파일에는 아키텍처와 현재 K를 기록한다. 재개할 때는 모델, 어댑터, 레이어 선택과 제외 설정을 유지한다. ai-toolkit Generate에서는 **Merge into weights**를 끈 Hook 모드로 사용한다. 기본 ComfyUI LoRA 로더는 토큰별 선택 연산을 수행할 수 없다. 일반 MOSS LoRA의 기존 Q/K/V 분리 저장 방식은 유지된다.

## 루프, Fold와 Route

[Input Injection과 Deep Supervision 안내](./loop-input-supervision-ko.md)에서 두 옵션의 적용 위치, 중간 손실 비중, 추가 호출 수와 Vast.ai 설치 방법을 확인할 수 있다. 두 옵션은 기존 예제에서 기본적으로 꺼져 있다.

기존 `train.anima_loop`와 `train.anima_optimizations`를 공유한다. 구간을 직접 지정할 때 1000이 고노이즈다. Simple 진행률은 참조 스케줄로 Timestep을 계산하므로 실제 모델의 샘플러와 진행률이 다를 수 있다. 예제는 학습 Timestep 820~1000에서 50% 확률로 Range 반복을 적용한다.

- **Layer**는 블록별로 반복하고 **Range**는 지정한 범위를 반복한다. 양 끝 블록을 포함한다. Krea 2 예제는 10~17번, MOSS 예제는 15~26번이다.
- **Random Loop Depth**가 켜지면 대상 순전파마다 최소~최대 통과 횟수를 균등하게 뽑는다. 첫 통과를 포함하므로 1은 추가 호출이 없다. 혼합 배치에서는 대상 행에만 반복 결과를 쓰지만 계산은 배치 전체에 수행한다.
- **Truncated Backpropagation**에서 0은 전체 역전파다. 예제의 2는 마지막 최대 두 번의 통과에 기울기를 연결한다. 앞쪽 통과를 다시 계산하지 않지만, 앞선 층으로 전달되는 기울기도 달라질 수 있다. 체크포인트 재계산은 같은 깊이와 토큰 위치를 사용한다.
- **학습 중 샘플에도 루프 적용**을 켜면 해당 Timestep 구간에서 고정 최대 깊이를 적용한다. 반복 시 편집 모델의 참조 K/V를 다시 계산한다. 일반 스텝에서는 기존 캐시를 사용한다. 학습 루프와 축소 설정은 어댑터를 불러올 때 자동으로 적용되지 않는다.
- **Fold**는 이웃 2×2 토큰을 평균하고 낮은 해상도에서 생긴 변화량을 원래 위치에 더한다. **Route**는 토큰 일부만 무작위로 선택하고 나머지를 우회시킨다. 두 방법 모두 학습 이미지에만 적용하며 텍스트와 참조 이미지 토큰은 유지한다. 두 방식은 동시에 선택할 수 없다.
- 각 단계에서 전체 → 약 1/4 → 약 1/16 → 약 1/4 → 전체 크기를 사용한다. 블록 수는 Krea 2가 2·2·18·4·2, MOSS가 3·3·27·6·3이다. 예제는 총 2,000스텝 중 마지막 200스텝에 전체 토큰으로 돌아온다. 검증과 샘플 생성에는 항상 전체 토큰을 쓴다.

루프는 계산량을 늘린다. 토큰 축소와 역전파 절단은 학습 결과를 바꿀 수 있다. 1536 버킷의 전체 토큰 구간까지 메모리에 맞는지 짧은 별도 작업으로 먼저 확인한다.

## 가속 조건과 확인 방법

| 설정 | 동작과 제한 |
| --- | --- |
| 자동 체크포인트 조절 | 첫 기울기 누적 구간은 설정한 비율을 사용한다. 이후 해상도, 배치, 텍스트·참조 길이, 어댑터, 반복 호출을 반영한다. 여유량 목표는 보장값이 아니다. 메모리 부족을 감지하면 자동 조절을 끈다. |
| Joint Attention 결과 재사용 | 자동 조절, 기본 모드의 동적 블록 컴파일, 어댑터 드롭아웃 0이 필요하다. 1024토큰 미만, 그래프가 끊긴 첫 호출, 직접 계산하는 블록은 캐시하지 않는다. 축소 구간에서도 사용하려면 `fold_direct: false`를 유지한다. |
| 어댑터 중간값 절약 | Krea 2의 SwiGLU와 MOSS의 SiTU 중간값을 역전파 때 다시 계산한다. TopK 마스크를 압축한다. 지원되는 LoKr와 DoRA 투영의 가중치 또는 인자를 재구성한다. 별도 후크가 있거나 구조가 맞지 않는 층은 원래 계산을 쓴다. |
| Q/K 정규화와 RoPE 통합 | NVIDIA, BF16, 헤드 폭 128에서 Triton의 순전파와 기울기를 원래 연산과 먼저 비교한다. 지원되지 않거나 검사에 실패하면 기존 연산을 유지한다. |

- 자동 조절과 어텐션 재사용에는 NVIDIA BF16, Gradient Checkpointing, 실제로 선택된 Flash 또는 cuDNN SDPA가 필요하다. 별도 레이어 오프로딩, 전체 모델 컴파일, 외부 어텐션 설정은 블록 가속과 함께 사용할 수 없다. 루프와 토큰 축소를 쓰려면 Transformer 레이어 오프로딩을 끈다.
- Krea 2의 고정 가중치 QKV 통합은 추가 가중치 버퍼를 사용한다. 예제는 이를 끈다. Low VRAM이나 양자화 사용 시에는 원래 투영을 유지한다. MOSS의 QKV는 처음부터 통합되어 있다. 예제는 두 모델 모두 ConvRot 8비트 가중치와 BF16 연산을 사용한다. 실제 모델 파일, 양자화 방식, PyTorch 환경에 따라 사용할 수 있는 연산이 다르다.
- **텍스트 인코더 출력 캐시**는 Qwen 출력까지만 저장한다. DiT 내부 텍스트 처리층은 계속 계산한다. 같은 캡션 변형을 다시 사용하며 캡션 드롭아웃용 임베딩을 별도로 준비한다. 매번 새로운 순서로 섞으려면 이 옵션과 일반 텍스트 캐시를 모두 끈다. 이미지 조건을 함께 인코딩하는 편집 작업은 해당 참조를 포함한 개별 캐시 경로를 유지한다.
- Krea 2는 토큰마다 12개 층의 2560차원 특징을 저장한다. BF16 512토큰일 때 텐서 하나가 약 30 MiB다. MOSS의 4096차원 특징은 같은 조건에서 약 4 MiB다. 실제 용량은 길이와 변형 수에 따라 달라진다. 캡션 캐시 배치 크기는 학습 배치와 별개다.
- 로그에서 `[Krea 2 RS]` 또는 `[MOSS-Image RS]`의 SDPA, `Adaptive checkpointing`, `attention reuse`, `Verified fused Triton`과 대체 연산 메시지를 확인한다. 캐시 준비·최초 컴파일·샘플 생성·저장 시간을 제외하고 같은 해상도와 배치, 캡션, 어댑터로 비교한다. 별도로 전체 작업의 소요 시간도 비교한다. 초당 이미지는 실제 처리한 이미지 수를 경과 초로 나눠 계산한다. 혼합 해상도에서는 버킷별 결과와 전체 평균을 함께 본다.

## Vast.ai 설치

[Vast.ai 설치와 업데이트 안내](./anima-optimizations-ko.md#vastai에서-시작하기)에 따라 이 저장소의 `main`을 설치하거나 업데이트한다. 기존 인스턴스는 먼저 학습과 GUI를 종료하고 작업 설정과 로컬 변경을 백업한다. 프로젝트 루트에서 `python3 -m manager launch`를 실행하면 새 GUI가 빌드된다.

GUI에서 위 예제를 가져온 뒤 작업 이름과 데이터셋 경로를 실제 값으로 지정한다. 예제는 같은 이름의 이미지와 MOSS JSON 파일을 사용한다. 일반 텍스트 캡션은 `caption_format: text`, `caption_ext: txt`, `caption_mode: single`로 바꾼다. 예제의 샘플 생성은 꺼져 있다. 학습 중 샘플을 보려면 Sampling에 프롬프트를 등록하고 생성을 켠다.
