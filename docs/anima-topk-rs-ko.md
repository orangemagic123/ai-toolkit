# Anima Base에서 TopKLoRA와 RS 4종 사용하기

28블록 Anima Base에서 TopKLoRA 단독과 LoKr + DoRA + TopKLoRA 혼합을 지원한다. [Anima Loop](./anima-loop-rs-ko.md)는 선택 사항이다. 새 작업의 RS 기본값은 모두 꺼짐이다. 이전 버전에서 TopKLoRA에 RS를 이미 켜 둔 경우에는 업데이트 후 지원 조건을 만족하는 기능이 작동한다.

## GUI 설정

| 구성 | Target Type | Use DoRA · LoKr | 학습 대상 | 새 작업용 YAML |
|---|---|---|---|---|
| 단독 | **TopKLoRA** | 해당 없음 | 선택한 Linear만 TopKLoRA로 학습 | [단독 예시](../config/examples/train_topklora_anima_loop_rs_vast.yaml) |
| 혼합 | **LoKr + TopKLoRA** | **켜기** | 선택한 Linear는 TopKLoRA, 나머지 학습 대상은 LoKr + DoRA | [혼합 예시](../config/examples/train_lokr_dora_topklora_anima_loop_rs_vast.yaml) |

1. **Model Architecture → Anima**를 선택한다. NVIDIA CUDA에서 본체와 텍스트 인코더를 고정하고 BF16으로 학습한다. Transformer 양자화, Low VRAM, Layer Offloading은 끈다. 일반 LoRA의 RS rank 256 제한은 TopKLoRA에 적용되지 않는다.
2. 위 표에서 학습 구성을 선택한다. **TopKLoRA · 토큰별 특징 선택**에서 적용 범위와 Rank, K, 역전파 방식을 정한다. 혼합형은 LoKr가 담당할 레이어를 남긴다. 모든 Linear를 TopKLoRA로 학습하려면 단독형을 사용한다.
3. **Attention Backend → Native / PyTorch SDPA**, **Compile Model → 켜기**, **Gradient Checkpointing → 켜기**로 설정한다. 자동 조절을 처음 쓸 때는 해상도별 체크포인팅을 100%로 시작할 수 있다. Advanced의 모델 설정은 `block_compile: true`, `compile_mode: default`, `compile_dynamic: true`로 둔다.
4. **Anima · 학습 가속**을 켜고 DiT 어텐션은 **자동**, 이미지 토큰 길이 동적 처리는 **켜기**로 둔다. **RS 4종 켜기**를 누른다. Full LoKr + DoRA 연산 최적화는 해당하는 혼합형 레이어에서만 쓰인다. 고정 가중치 QKV / KV 통합은 별도 옵션이며 추가 VRAM을 쓴다.
5. 반복 학습이 필요하면 **Anima Loop Training · 루프 학습**에서 **Layer · 블록별** 또는 **Range · 구간 전체**를 선택한다. 전체 토큰을 유지하거나 [Fold 또는 Route](./anima-fold-gui-ko.md)를 함께 사용할 수 있다. 축소 중에도 RS 4종을 쓰려면 **축소 구간에서 블록 재계산 생략**을 끈다. 10~17번 블록을 두 번 통과하면 반복 대상이 있는 배치의 호출 횟수는 28회에서 36회가 된다. 반복 범위에 속하는 이미지가 하나여도 배치 전체에 필요한 메모리를 계산한다.

**RS 4/4 선택**은 설정 상태다. 실제 활성화 여부는 아래 로그로 확인한다. 버튼은 네 스위치만 바꾼다. 배치와 누적, EMA, 캡션 처리, LoKr Factor, TopKLoRA의 적용 범위나 K 일정, Loop, VRAM 여유 목표는 기존 값이 유지된다.

## 실행 로그 읽기

| 설정 키 | 학습 중 확인할 내용 |
|---|---|
| `rs_memory` | 첫 기울기 누적 구간은 기존 체크포인팅 비율을 따른다. 그 뒤 `[Anima RS]`의 `direct`, `checkpoint`, `loop_extra`로 실제 호출 수를 확인한다. 선택한 레이어, 전체 Rank, 배치, 이미지·텍스트 길이, 반복 호출과 LoKr의 가중치 비용을 반영한다. 여유가 부족하면 `rs_reserve_mib`를 높인다. |
| `rs_replay` | `Compiled selective self-attention checkpoint active`와 `cache_self`를 확인한다. 자동 조절, 기본 모드의 동적 블록 컴파일, 어댑터 드롭아웃 0이 필요하다. Flash 또는 cuDNN SDPA가 선택되고, 마스크가 없는 이미지 토큰이 1,024개 이상이며 텍스트 문맥이 더 짧을 때 시도한다. 여유가 부족하거나 전부 직접 실행하면 0일 수 있다. 반복 호출마다 별도로 관리한다. |
| `rs_lora` | `Compact TopKLoRA gates=`에 실제 적용 레이어 수가 표시된다. 혼합형의 LoKr + DoRA는 별도로 `Compact LoKr+DoRA Linear=`를 확인한다. 단독형에서 V만 선택하면 `Compact TopKLoRA MLP=0/28`이어도 정상이다. |
| `rs_norm` | `Verified Triton Q/K RMSNorm + RoPE`가 표시되면 사전 검사를 통과했다. 실패 시 기존 Q/K 정규화와 RoPE를 사용한다. |

- STE는 순전파에서 고른 특징의 불리언 마스크와 입력을 보관하고 역전파 때 FP32 소프트맥스를 계산한다. Hard는 미분에 필요한 마스크만 남긴다. K가 Rank와 같으면 모든 특징이 통과한다.
- MLP가 학습 대상이면 지원하는 출력 레이어의 GELU 중간값도 역전파 때 복원한다. 폭 8,192인 MLP의 양쪽에 같은 Rank의 TopKLoRA가 있고 Rank가 128 이하면 사전 검사 후 Triton 통합을 시도한다. 단독형은 `Triton projections`, 혼합형은 `Triton TopKLoRA projections`로 통합된 블록 수를 표시한다. 통합을 사용할 수 없어도 마스크 절약과 지원하는 GELU 복원은 동작한다.
- `[TopKLoRA]`의 `active k`로 현재 K를 확인한다. K를 줄여도 Rank 크기의 투영을 계산한다. 속도나 메모리가 K에 비례해 줄지는 않는다. `[Anima Loop]`의 `looped`는 실제로 반복 결과를 적용한 이미지 수다.
- 40블록 Anima-2.9B와 DoRA를 끈 LoKr + TopKLoRA는 기존 학습 경로를 사용한다. RS 자동 조절과 재사용에는 Flash 또는 cuDNN SDPA가 필요하다. [RS 공통 조건](./anima-rs-ko.md)과 [LoKr + DoRA 조건](./anima-lokr-rs-ko.md)도 참고한다.
- 기존 [TopKLoRA 저장 및 추론 형식](./topklora-anima-ko.md)을 유지한다. 이어학습은 네트워크 구성과 학습 대상을 유지한 채 RS 스위치만 변경할 수 있다. 네트워크 종류나 대상 레이어를 바꿀 때는 새 작업 이름을 사용한다.

## Vast.ai에서 사용하기

예시 YAML은 **New Job → Show Advanced → Import Config → Show Simple** 순서로 불러온다. 작업 이름과 데이터 경로를 바꾼다. 두 예시 모두 V, Rank 128, K 64 → 16, STE, Loop C 혼합 50%, 1024 해상도, 배치 1, 누적 1, 여유 목표 3,072 MiB를 사용한다. 혼합형은 Full LoKr Factor 4를 사용한다. MOSS JSON과 캡션 변형 캐시 4개를 사용하므로 텍스트 파일을 쓸 때는 캡션 형식과 확장자, 모드를 바꾼다.

새 인스턴스 설치와 기존 인스턴스 업데이트는 [Vast.ai 설치 안내](./anima-optimizations-ko.md#vastai에서-시작하기)를 따른다. 업데이트 전에는 학습과 UI를 종료하고 로컬 변경 사항을 백업한다. 이 저장소의 `main`을 업데이트한 뒤 UI를 다시 빌드해 실행하면 두 구성 모두 학습 가속 카드에서 선택할 수 있다.

### 대여 GPU에서만 실행할 수 있는 선택 검사

학습을 시작하기 전 대여 인스턴스의 프로젝트 루트에서 GUI와 같은 Python 환경으로 실행한다. 합성 블록 한 개로 출력과 입력·어댑터 기울기의 차이, 블록 시간과 메모리를 비교한다. 기본값은 Cross-Attention V와 최종 K 16이다. 다른 대상을 확인하려면 예를 들어 `--topk-target attn_mlp`를 추가한다.

```bash
python scripts/benchmark_anima_training.py --adapter topklora --rs --compile --checkpoint --no-fusion --resolution 1024 --steps 10
python scripts/benchmark_anima_training.py --adapter lokr_dora_topklora --rs --compile --checkpoint --no-fusion --resolution 1024 --steps 10
```

이 검사는 전체 모델의 자동 VRAM 조절, Loop 반복, 데이터 로딩, 옵티마이저와 저장 시간을 포함하지 않는다. 실제 처리량은 같은 데이터와 버킷, 배치, 누적, K, Loop 조건에서 컴파일과 캐시 준비가 끝난 뒤 비교한다. CPU 검사는 작은 모델과 대체 연산을 사용한다. 실제 CUDA·Triton 동작이나 성능은 대여 장비에서 별도로 확인해야 한다.
