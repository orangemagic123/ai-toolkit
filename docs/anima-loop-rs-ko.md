# Anima Loop에서 RS 4종 사용하기

28블록 Anima Base에서 일반 LoRA, LoKr 단독, DoRA 단독, LoKr + DoRA, [TopKLoRA 단독과 LoKr + DoRA + TopKLoRA 혼합](./anima-topk-rs-ko.md)을 지원한다. `Layer · 블록별`과 `Range · 구간 전체` 모두 사용할 수 있다. [LoKr + DoRA용 예시 YAML](../config/examples/train_lokr_dora_anima_loop_rs_vast.yaml)은 새 작업용이다.

## GUI 설정

통과 횟수를 무작위로 고르거나 마지막 몇 회만 역전파하려면 [Random Loop Depth와 Truncated Backpropagation 안내](./anima-loop-depth-ko.md)를 참고한다. 두 옵션은 기본값이 꺼짐이며 아래 기존 설정을 그대로 사용할 수 있다.

1. 모델은 **Anima**를 선택한다. **Target Type**에서 **LoRA**나 **LoKr**를 선택한다. **Use DoRA**를 켜면 각각 DoRA 단독과 LoKr + DoRA를 학습한다. TopKLoRA는 **TopKLoRA**를 선택하거나 **LoKr + TopKLoRA**에서 **Use DoRA · LoKr**를 켠다. BF16 학습과 고정된 본체·텍스트 인코더를 사용한다.
2. 상위 **Attention Backend**를 **Native / PyTorch SDPA**로 설정한다. **Compile Model**과 **Gradient Checkpointing**을 켜고 처음에는 100%로 둔다. Transformer 양자화, Low VRAM, Layer Offloading은 끈다.
3. **Anima Loop Training · 루프 학습**을 켠다. 기존 작업에서는 반복 방식, 구간과 확률을 유지한다. 새 예시는 **C 혼합 · 50%**로, 지정한 시간 구간에 해당하는 예측에만 50% 확률로 루프를 적용한다. **학습 중 샘플에도 루프 적용**은 별도 설정이다.
4. **Anima · 학습 가속**을 켠다. DiT 어텐션은 **자동**, 이미지 토큰 길이 동적 처리는 **켜기**로 설정한다. Full LoKr + DoRA라면 전용 연산 최적화도 켠다. 기본값은 **끄기 · 전체 토큰**이다. [이미지 토큰 축소](./anima-fold-gui-ko.md)를 함께 쓰려면 **Fold**와 **Route** 중 하나를 고르고 **축소 구간에서 블록 재계산 생략**을 끈다.
5. **RS 4종 켜기**를 누른다. **RS 4/4 선택**은 네 옵션을 선택한 상태다. 이때 버튼에는 **RS 4종 끄기**가 표시된다. 실제 적용 여부는 다음 절의 로그로 확인한다.

![C 혼합과 RS 4종을 선택한 LoKr + DoRA 설정](./anima-loop-rs-gui-preview.png)

**새 작업에서 예시 불러오기**는 **New Job → Show Advanced → Import Config → Show Simple** 순서로 진행한다. 작업 이름과 데이터 경로를 수정한다. 기본값은 1024 해상도, 배치 1, 누적 1, Auto Factor, AdamW, VRAM 여유 목표 3,072 MiB, MOSS JSON이다. 일반 텍스트 캡션은 **Caption Format**을 `Text / Raw JSON Prompt`, **Caption Extension**을 `txt`, **Caption Mode**를 `Single Caption`으로 변경한다.

**기존 작업**의 루프 설정과 RS 스위치는 자동으로 바뀌지 않는다. 이전 버전에서 둘을 함께 켜 두었다면 업데이트 후 조건을 만족하는 RS 기능이 작동한다. 기존 동작을 유지하려면 RS 네 항목만 끈다. 어댑터 저장 형식과 옵티마이저 설정은 그대로 사용한다.

## 실제로 적용됐는지 확인하기

| 항목 | 학습 로그와 의미 |
|---|---|
| 루프 적용 | `[Anima Loop]`의 `looped`는 반복된 이미지 수다. 같은 배치에서 일부 이미지만 대상이어도 반복 계산은 전체 배치로 실행하고 대상 행에만 결과를 적용한다. |
| VRAM 자동 조절 | 워밍업 뒤 `[Anima RS]`의 `direct`, `checkpoint`는 실제 블록 호출 수 기준이다. C 설정에서 10~17번을 한 번 더 통과하면 28회에서 36회가 되고 `loop_extra=8`이 표시된다. 반복이 없는 배치는 28회로 계산한다. 계획이 바뀔 때만 로그를 남긴다. |
| 셀프 어텐션 재사용 | `cache_self`는 재사용을 계획한 호출 수다. 첫 실행 성공 시 `Compiled selective self-attention checkpoint active`가 표시된다. 같은 블록도 호출마다 입력이 달라 결과를 따로 보관한다. |
| 어댑터 중간값 절약 | `Compact TopKLoRA gates`, `Compact LoKr Linear`, `Compact DoRA Linear`, `Compact LoKr+DoRA Linear` 또는 `Compact LoRA MLP`로 대상 레이어 수를 확인한다. Full LoKr에서 `Triton gradients=0`이어도 지원하는 레이어는 PyTorch로 복원할 수 있다. |
| Q/K 정규화와 RoPE 통합 | `Verified Triton Q/K`는 GPU에서 사전 검사를 통과했다는 의미다. 검사 실패 시 기존 연산을 유지한다. |

자동 조절은 Flash 또는 cuDNN SDPA가 필요하다. 선택적 재사용에는 기본 모드의 동적 블록 컴파일, 어댑터 드롭아웃 0, 마스크 없는 이미지 토큰 1,024개 이상, 이미지보다 짧은 텍스트가 필요하다. 모든 호출을 바로 계산하거나 여유 메모리가 부족하면 `cache_self=0`일 수 있다.

해상도별 체크포인팅 비율은 원래 블록 위치에 먼저 적용한다. `Range`에서 마지막 블록에 묶인 추가 호출도 해당 위치의 설정을 따른다. 기존 직접 실행 구간을 유지하면서 체크포인팅 대상의 재계산만 줄인다. OOM이 발생하면 그 작업에서 자동 조절과 선택적 재사용이 멈춘다. 배치를 줄이거나 여유 목표를 높인 뒤 다시 실행한다.

## Vast.ai 설치

[설치와 업데이트 안내](./anima-optimizations-ko.md#vastai에서-시작하기)에 따라 이 저장소의 `main`을 설치하거나 업데이트한다. 기존 인스턴스는 학습과 UI를 종료한 뒤 로컬 변경 사항과 작업 설정을 백업한다. 프로젝트 루트에서 `python3 -m manager launch`를 실행하면 새 GUI가 빌드된다.

## 검증 범위

PC에서는 작은 CPU 모델로 출력과 기울기를 비교했다. CUDA 메모리와 Triton 호출은 테스트용 대체 경로로 검증했다. 대여 GPU의 처리량과 피크 VRAM은 측정하지 않았다.
