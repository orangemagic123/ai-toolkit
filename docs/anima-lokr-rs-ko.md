# Anima Base · LoKr + DoRA에서 RS 4종 사용하기

[전체 설정 예시](../config/examples/train_lokr_dora_anima_rs_vast.yaml) · [GUI 화면](./anima-lokr-rs-gui-preview.png) · [일반 LoRA와 공통 조건](./anima-rs-ko.md)

**Anima Loop**와 함께 사용하려면 [루프용 설치 파일과 설정](./anima-loop-rs-ko.md)을 참고한다. PR #30 시점의 배포본은 루프를 켜면 RS를 건너뛴다.

**Anima Base 28블록, NVIDIA CUDA, BF16**을 사용한다. Full LoKr와 분해형 LoKr 모두 DoRA를 켜면 대상이 된다. 기존 작업은 저장된 스위치를 그대로 읽는다. RS를 켜 둔 LoKr + DoRA 작업은 이제 조건을 만족하면 RS를 사용한다. 예전 동작을 원하면 RS 네 항목만 끄면 된다.

## GUI

1. **Target → Target Type → LoKr**를 선택하고 **Use DoRA**를 켠다. 이어서 학습할 때는 기존 Factor, 랭크, 학습 레이어, 옵티마이저를 유지한다.
2. **Gradient Checkpointing**을 켜고 우선 100%로 지정한다. **Compile Model**을 켜서 기본 모드의 동적 블록 컴파일을 사용한다. 상위 Attention Backend는 Native로 설정한다.
3. **Anima · 학습 가속**을 켜고 DiT 어텐션은 **자동**으로 둔다. **블록 컴파일 시 이미지 토큰 길이만 동적으로 처리**를 켠다. Full LoKr는 **Full LoKr + DoRA 연산 최적화**도 켜 둔다.
4. **RS 가속 · Anima Base · LoKr + DoRA → RS 4종 켜기**를 누른다. 개별 항목도 따로 선택할 수 있다. 버튼은 RS 스위치 네 개만 바꾼다. 다른 설정과 VRAM 여유 목표는 유지된다.

![LoKr + DoRA용 RS 옵션을 모두 켠 Anima 학습 가속 카드](./anima-lokr-rs-gui-preview.png)

## 실제로 적용되는 기능

| 설정 키 | LoKr + DoRA 동작 | 시작 로그에서 확인할 내용 |
|---|---|---|
| `rs_memory` | 첫 기울기 누적 구간 이후 CUDA 여유량, 배치와 토큰 수, 실제 학습 레이어의 행렬 크기와 기울기 용량으로 재계산을 줄일 블록 수를 정한다. | `LoKr+DoRA additional memory`, `direct=`, `checkpoint=` |
| `rs_replay` | 체크포인트로 남은 블록 중 여유 메모리에 맞는 블록만 셀프 어텐션 결과를 같은 역전파에서 재사용한다. | `cache_self=`, `Compiled selective self-attention checkpoint active` |
| `rs_lora` | 기존 키를 공유한다. 큰 DoRA 가중치와 MLP의 GELU 출력을 역전파 때 복원한다. Full LoKr에서는 지원되는 행렬에 한해 Triton으로 복원과 기울기 계산을 통합한다. | `Compact LoKr+DoRA Linear=`, `MLP=`, `Triton gradients=` |
| `rs_norm` | Q/K의 RMSNorm과 RoPE를 통합한다. 장치에서 출력과 기울기를 먼저 검사한다. | `Verified Triton Q/K` |

- 자동 조절에는 Flash 또는 cuDNN SDPA가 필요하다. 기존 해상도별 체크포인팅 비율은 재계산할 블록의 상한으로 남는다. 메모리가 부족하면 자동 조절과 선택적 재사용이 중단되며 기존 학습기의 OOM 처리를 따른다.
- 선택적 재사용은 자동 조절을 켰을 때 동작한다. 어댑터 드롭아웃 0, 마스크 없는 이미지 토큰 1,024개 이상, 이미지보다 짧은 텍스트 문맥이 필요하다. 모든 블록이 직접 실행되거나 여유 메모리가 작으면 `cache_self=0`일 수 있다. [Fold와 Route](./anima-fold-gui-ko.md)에서도 재계산 생략을 끄면 각 호출의 실제 토큰 수로 두 기능을 적용한다.
- 중간값 절약은 편향 없는 고정 Linear, FP32 DoRA 크기 파라미터, 드롭아웃이 없는 어댑터를 대상으로 한다. 훅이나 별도 메모리 관리가 있는 레이어는 기존 경로를 쓴다. 분해형 LoKr와 Triton 사전 검사를 통과하지 못한 레이어에서도 지원되는 PyTorch 복원 경로를 쓸 수 있다.
- 본체와 텍스트 인코더를 고정한다. [LoKr + DoRA + TopKLoRA 혼합](./anima-topk-rs-ko.md)도 지원한다. Anima-2.9B, DoRA를 끈 LoKr + TopKLoRA, 양자화된 본체, Low VRAM, 레이어 오프로딩, 전체 모델 컴파일은 RS를 건너뛴다. LoKr와 DoRA를 각각 단독으로 쓰는 방법은 [RS 설정](./anima-rs-ko.md)을 참고한다. 기존 QKV 통합은 DoRA가 적용된 그룹을 합치지 않는다.

## Vast.ai에서 적용하기

[설치와 업데이트 안내](./anima-optimizations-ko.md#vastai에서-시작하기)에 따라 이 저장소의 `main`을 설치하거나 업데이트한다. 기존 설치를 갱신하기 전에는 학습과 UI를 종료하고 로컬 변경 사항과 작업 설정을 백업한다. 프로젝트 루트에서 `python3 -m manager launch`를 실행하면 UI도 다시 빌드된다.

새 YAML은 Auto Factor, Full LoKr, MOSS JSON, 배치 1, 누적 1, 1024 버킷, AdamW, VRAM 여유 목표 3,072MiB로 시작한다. 기본 여유 목표는 2,048MiB이며 상한을 보장하지 않는다. 기존 작업에서 전체 예시를 덮어쓸 필요는 없다. `network.type: lokr`, `network.use_dora: true`를 확인하고 `train.anima_optimizations`에 아래 값을 합친다.

```yaml
enabled: true
attention: auto
dynamic_sequence: true
fast_lokr: true
rs_memory: true
rs_reserve_mib: 3072
rs_replay: true
rs_lora: true
rs_norm: true
```

## 성능 확인

모델을 내려받기 전에 대여 GPU에서 합성 블록을 비교할 수 있다. Auto는 `--lokr-factor -1`이며 기존 Factor가 4라면 `--lokr-factor 4`를 사용한다.

```bash
python scripts/benchmark_anima_training.py --adapter lokr_dora --lokr-factor -1 --rs --compile --checkpoint --no-fusion --resolution 1024 --steps 10
```

단일 블록 검사는 순전파, 역전파, 출력과 기울기 차이, 피크 메모리를 비교한다. 전체 모델의 자동 메모리 조절, 옵티마이저, 캐시·샘플 생성이나 파일 저장 시간은 포함하지 않는다. 실제 장/초는 같은 GPU, 해상도, 배치, 누적, 학습 레이어를 유지하고 컴파일과 캐시 준비가 끝난 뒤 비교한다. 중간값 복원에는 추가 계산이 들기 때문에 장치와 설정에 따라 이득이 다르다.

로컬에서는 작은 CPU 블록으로 출력·기울기, 체크포인팅, 분해형의 배율, 저장과 재개 후 옵티마이저 갱신을 검사했다. GPU용 커널은 오프라인 컴파일과 CPU 인터프리터로 검사했다. 실제 CUDA 학습 속도와 전체 모델의 피크 VRAM은 아직 측정하지 않았다. [일반 LoRA의 기존 측정치](./anima-rs-ko.md)는 LoKr + DoRA의 성능 예측에 사용하지 않는다.
