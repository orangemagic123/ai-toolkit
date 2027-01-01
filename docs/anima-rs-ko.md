# Anima Base의 RS 가속 · LoRA, LoKr, DoRA, TopKLoRA

일반 LoRA용으로 이식한 [라스파이의 RS Anima boost](https://github.com/raspie10032/RS-MOSS-Trainer/tree/744a0dbdebdc947c0c1030efb586312569827f29/dual_gpu/anima_boost/boost)를 LoKr 단독, DoRA 단독, LoKr + DoRA와 [TopKLoRA 단독·혼합](./anima-topk-rs-ko.md)에도 적용했다. 네 옵션의 기본값은 모두 꺼짐이다. 기존 설정에서 RS를 명시적으로 켠 작업은 지원 조건을 만족하면 새 경로를 사용한다. 학습 대상, rank, 배치, 누적 횟수, 옵티마이저, 저장 키는 유지한다.

**LoKr + DoRA**를 사용한다면 [Vast.ai 설치와 설정 안내](./anima-lokr-rs-ko.md)부터 확인한다. 구형 LoRA 전용 압축본에는 이 기능이 없다.

**Anima Loop**를 켜고 RS 4종을 사용할 수 있다. [반복 학습용 배포본과 GUI 설정](./anima-loop-rs-ko.md)을 참고한다.

## Vast.ai에서 시작하기

[설치와 업데이트 안내](./anima-optimizations-ko.md)를 따라 이 저장소의 `main`을 준비한다. 프로젝트 루트에서 `python3 -m manager launch`를 실행하면 UI도 다시 빌드한다. Linux에서는 PyTorch의 SDPA와 Triton을 사용한다. 이 기능만을 위한 별도 FlashAttention 패키지나 Windows 바이너리는 필요하지 않다.

## GUI에서 설정하기

1. 기존 작업을 복제하고 이름을 바꾼다. **Anima Base**, **BF16**을 선택한다. Target에서 **LoRA** 또는 **LoKr**를 선택한다. **Use DoRA**를 켜면 각각 DoRA 단독과 LoKr + DoRA가 된다. 기존 학습 범위에 AdaLN이 있으면 그대로 둔다.
2. **Anima · 학습 가속**을 켠다. 상위 Attention Backend는 Native, 카드 안의 DiT 어텐션은 자동으로 둔다. Linux에서는 Flash SDPA, Windows에서는 cuDNN SDPA부터 순전파와 역전파를 확인한다.
3. **Gradient Checkpointing**을 켜고 100%에서 시작한다. 주로 사용하는 해상도의 기존 비율을 유지해도 된다. 자동 조절은 기존에 체크포인팅하지 않던 블록을 강제로 다시 계산하지 않는다.
4. **RS 가속 · Anima Base**에서 **RS 4종 켜기**를 누르거나 아래 옵션을 개별 선택한다. 어텐션 재사용에는 **Compile Model**을 켠다. 일반 LoRA는 QKV 통합을 끄면 최대 약 896MiB를 아낄 수 있다. DoRA를 적용한 QKV는 개별 계산한다.

| GUI 항목 | YAML 키 | 동작 |
|---|---|---|
| 여유 VRAM에 맞춰 블록 재계산 줄이기 | `rs_memory` | 워밍업은 기존 비율로 진행한다. 이후 배치·토큰 수·텍스트 길이와 CUDA 여유 메모리에 따라 재계산을 줄인다. [Fold 또는 Route와 Loop](./anima-fold-gui-ko.md)를 사용하면 각 호출의 토큰 수를 따로 계산한다. |
| 남겨 둘 VRAM 목표 | `rs_reserve_mib` | 기본 2,048MiB. 여유량 추정에 쓰는 값이다. 새 크기를 처음 처리할 때는 512MiB를 추가로 남겨 본다. 실제 메모리 사용량의 상한을 보장하지 않는다. 메모리가 빠듯하거나 첫 역전파에서 오래 멈추면 2,560~3,072MiB로 높여 본다. |
| 체크포인트에서 셀프 어텐션 결과 재사용 | `rs_replay` | `rs_memory` 아래의 선택 사항이다. 체크포인트별로 셀프 어텐션 출력을 같은 역전파에만 재사용한다. 추가 컴파일이 필요하다. 짧은 학습이면 꺼 두고 비교한다. |
| 어댑터 중간값 절약 | `rs_lora` | 역전파 때 지원하는 MLP의 GELU 출력을 복원한다. LoKr 단독은 인자별 행렬곱, DoRA 단독은 크기를 조절한 잔차, LoKr + DoRA는 큰 가중치를 작은 인자에서 복원한다. TopKLoRA는 특징 선택 결과를 불리언 마스크로 보관하고 STE의 소프트맥스를 역전파 때 계산한다. |
| Q/K 정규화와 RoPE 통합 | `rs_norm` | Triton에서 Q/K의 RMSNorm과 위치 회전을 함께 처리한다. 각 모델에 설정된 epsilon을 읽고 시작할 때 출력과 입력 기울기를 비교한다. |

기존 작업에서 **텍스트 캐시, 캡션 셔플, 드롭아웃과 태그 보호** 설정을 그대로 유지해도 된다. [최종 조건 캐시](./anima-optimizations-ko.md)는 별도 기능이다. 캐시를 켜면 정해진 수의 캡션 변형을 재사용하므로 매번 새로 섞어야 하는 작업은 캐시를 꺼 둔다.

## YAML과 호환성

[새 작업용 예시](../config/examples/train_lora_anima_rs_vast.yaml)는 MOSS JSON, LoRA rank 32, alpha 16, 배치 1, 누적 1, 1024 버킷, weighted, AdamW, 2,000스텝을 사용한다. 데이터 경로와 학습 조건은 자신의 데이터에 맞춘다. 기존 작업에는 아래 항목을 기존 `train.anima_optimizations` 아래에 합친다.

```yaml
enabled: true
attention: auto
rs_memory: true
rs_reserve_mib: 2048
rs_replay: true
rs_lora: true
rs_norm: true
```

- 28블록 Anima Base, NVIDIA CUDA, BF16, 고정된 본체와 텍스트 인코더에서 사용한다. 지원 대상은 일반 LoRA rank 256 이하, LoKr 단독, DoRA 단독, LoKr + DoRA, TopKLoRA 단독, LoKr + DoRA + TopKLoRA 혼합이다. Anima-2.9B, DoRA를 끈 LoKr + TopKLoRA, 연속 NoRA, 양자화, 오프로딩, Low VRAM, 별도 어텐션, 전체 모델 컴파일은 기존 처리를 유지한다.
- 자동 조절은 Flash 또는 cuDNN SDPA 검사에 통과해야 작동한다. 수동 0%에서는 이미 모든 블록이 중간값을 유지한다. 메모리 부족을 감지하면 해당 작업의 자동 조절과 선택적 재사용을 중지하고 원래 비율로 돌아간다. 기존 학습기의 OOM 처리에 따라 실패 배치가 건너뛰어질 수 있다.
- 셀프 어텐션 재사용은 기본 모드의 동적 블록 컴파일, 어댑터 드롭아웃 0, 마스크가 없는 이미지 토큰 1,024개 이상, 더 짧은 텍스트 문맥에서 시도한다. 별도 그래프가 필요한 첫 블록이나 별도 제어 입력은 일반 체크포인팅을 사용한다. 여유 메모리가 충분해 모든 블록을 바로 처리하면 재사용할 체크포인트가 없다.
- MLP 통합 커널은 폭 8,192의 MLP에서 두 투영 모두 일반 LoRA이거나 모두 TopKLoRA이고, rank가 같으며 1~128일 때 사용한다. 드롭아웃, 개별 훅 등 호환되지 않는 레이어는 기존 경로를 사용한다. Triton이 없거나 사전 검사에 실패하면 해당 커널만 제외한다. 블록 컴파일 자체의 PyTorch 및 Triton 요구 사항은 여전히 적용된다.
- 저장 형식과 옵티마이저 상태는 기존 도구를 사용한다. 이어학습 때는 본체, 어댑터 종류, rank, 학습 대상, 옵티마이저를 유지한다. 가속만 해제하려면 네 가지 `rs_*` 스위치를 끈다. 샘플에 네거티브 프롬프트가 생략되어도 Anima는 빈 문자열로 처리한다.

## 실행 확인

`[Anima RS]` 로그에서 `Compact LoRA MLP=28/28`, `Triton projections=28`, `Verified Triton Q/K` 등의 적용 결과를 확인할 수 있다. 실제 개수는 선택한 학습 레이어에 따라 달라진다. `direct=17/28, checkpoint=11, cache_self=10`은 17개 블록의 중간값을 유지하고 나머지 11개를 체크포인팅하며 그중 10개에서 셀프 어텐션 결과를 보관한다는 뜻이다. 재사용 컴파일은 `Compiled selective self-attention checkpoint active`로 확인한다.

대여 GPU에서 모델을 다운로드하지 않고 합성 블록으로 먼저 검사할 수 있다. 프로젝트 의존성이 설치된 Python에서 실행한다. GUI와 같은 가상환경을 사용한다.

```bash
python scripts/benchmark_anima_training.py --adapter lora --rs --compile --checkpoint --no-fusion --resolution 1024 --steps 10
```

단일 블록 검사에는 전체 메모리 조절, 캐시 생성, 옵티마이저 시간이 포함되지 않는다. 실제 작업 속도는 동일한 데이터와 같은 버킷, 배치, 누적, 학습 대상, 저장·샘플 주기로 확인한다. 첫 컴파일, 캐시 생성과 저장 시간을 포함한 총 소요 시간도 함께 본다.

## 일반 LoRA의 기존 로컬 검증 결과

Windows, RTX 5070 Ti 16GB, PyTorch 2.9.1+cu130, Triton Windows 3.5.1.post24, cuDNN SDPA에서 확인했다. 실제 Anima Base v1.0 가중치와 832×1216 합성 이미지 한 장을 반복 사용했다. LoRA rank 32, alpha 16, **AdaLN을 포함한 전체 448개 어댑터와 학습 가중치 69,271,552개**를 세 조건에서 동일하게 유지했다. 배치 1, 누적 1, AdamW, 학습률 0.0001, weighted, BF16, 시드 42, 고정 MOSS 캡션, latent 캐시, 최종 조건 캐시, 동적 블록 컴파일을 사용했다. 기존 Anima 가속은 세 조건에서 모두 켜고 QKV 통합은 모두 껐다. 샘플은 생성하지 않았다.

기존 100% → 기존 50% → RS → RS → 기존 50% → 기존 100% 순으로 각 35스텝을 실행했다. RS는 기존 100%에서 시작해 새 옵션 네 개를 모두 켜고 VRAM 여유 목표를 2,048MiB로 뒀다. 처음 5스텝을 제외하고 매 스텝 끝에서 CUDA를 동기화했다. 통합 처리량은 조건별 이미지 60장을 실제 측정 구간의 합계 시간으로 나눈 값이다. [스텝별 측정값 180개](./anima-rs-benchmark.csv)를 함께 제공한다.

| 조건 | 각 회 장/초 | 통합 장/초 | 평균 초/장 | 최대 할당 GiB | 예열 포함 35스텝 경과 초 |
|---|---:|---:|---:|---:|---:|
| 기존 체크포인팅 100% | 1.047 / 1.049 | 1.048 | 0.954 | 5.75 | 56 / 42 |
| 기존 체크포인팅 50% | 1.181 / 1.250 | 1.215 | 0.823 | 11.31 | 38 / 36 |
| RS 자동 + 결과 재사용 + MLP + Q/K | 1.316 / 1.335 | 1.325 | 0.754 | 11.49 | 41 / 61 |

예열 후 처리량은 기존 100%보다 **26.5%**, 기존 50%보다 **9.1%** 높았다. 이득의 일부는 VRAM을 더 써서 재계산을 줄인 결과다. 메모리는 예열 직후 피크 카운터를 초기화한 뒤의 PyTorch 최대 할당량이다. CUDA 드라이버 사용량과 할당기가 예약한 전체 메모리는 더 클 수 있다. 마지막 열은 진행 표시줄에 찍힌 대략적인 시간으로 모델 로딩, 데이터 준비와 마지막 파일 저장을 제외한다. 컴파일 캐시, 드라이버와 동시 실행 환경의 영향을 받으므로 짧은 작업에서 같은 단축률을 기대하기 어렵다.

여섯 개 저장 파일의 1,344개 키, 모양, dtype과 alpha가 일치했고 모든 LoRA 가중치가 유한했다. 같은 회차의 기존 설정과 RS 간 최종 가중치 상대 L2 차이는 0.69~1.86%였다. 같은 설정끼리 두 번 돌린 차이도 0.69~2.05%였다. 분모는 비교 기준이 된 첫 실행의 가중치 L2 노름이다. BF16 커널과 계산 순서가 달라질 수 있어 비트 단위로 동일한 파일을 보장하지 않는다.

별도 호환성 검사에서 384 해상도 두 비율로 배치 2, 기울기 누적 2를 사용했다. 4스텝에서 저장한 뒤 RS를 끄고 같은 가중치와 옵티마이저 상태를 불러와 6스텝까지 학습했다. 네거티브 프롬프트가 생략된 384×384 미리보기 생성과 저장도 확인했다. 당시 버전에서는 LoKr+DoRA와 Anima Loop를 함께 사용한 작업, TopKLoRA, 40블록 Anima-2.9B가 RS 전용 연산을 건너뛰고 각각 학습과 저장을 마쳤다. 이 기록은 루프용 RS를 추가하기 전의 결과다.

위 단일 블록 검사에서 기존 Anima 블록 컴파일은 32.27ms, RS 커널 적용은 31.29ms, 셀프 어텐션 재사용까지 적용하면 29.62ms였다. 1024×1024 합성 입력에서 각 조건을 10회씩 세 그룹으로 측정한 중앙값이다. 이 수치는 위의 전체 모델 장/초 계산에 사용하지 않았다.

이 결과는 로컬 한 장비의 속도 검증이다. 장기 수렴, 그림 품질, Vast.ai의 Linux GPU 성능은 별도 검증이 필요하다. 다른 구조인 RS-Fold32의 초당 16장 기록은 이 표와 직접 비교할 수 없다.

## 이식 범위와 출처

[메모리 배분과 재계산](https://github.com/raspie10032/RS-MOSS-Trainer/blob/744a0dbdebdc947c0c1030efb586312569827f29/dual_gpu/anima_boost/boost/routing.py), [셀프 어텐션 보관](https://github.com/raspie10032/RS-MOSS-Trainer/blob/744a0dbdebdc947c0c1030efb586312569827f29/dual_gpu/anima_boost/boost/replay.py), [중간값 복원](https://github.com/raspie10032/RS-MOSS-Trainer/blob/744a0dbdebdc947c0c1030efb586312569827f29/dual_gpu/anima_boost/boost/stages.py), [LoRA 투영](https://github.com/raspie10032/RS-MOSS-Trainer/blob/744a0dbdebdc947c0c1030efb586312569827f29/dual_gpu/anima_boost/boost/projection.py), [정규화](https://github.com/raspie10032/RS-MOSS-Trainer/blob/744a0dbdebdc947c0c1030efb586312569827f29/dual_gpu/anima_boost/boost/norm.py)를 참고해 Diffusers의 텐서 배치, ai-toolkit의 이미지별 LoRA 배율, 기존 블록 컴파일 및 해상도별 체크포인팅에 맞췄다. [이식 코드와 저작권 고지](../extensions_built_in/diffusion_models/anima/rs/NOTICE) 및 [Apache-2.0](../extensions_built_in/diffusion_models/anima/rs/LICENSE)을 포함했다.

본체를 4비트나 FP8로 바꾸는 경로, 동결된 AdaLN을 가정하는 연산, 별도 네이티브 FlashAttention 역전파, 비동기 듀얼 GPU 옵티마이저는 포함하지 않았다. 기존의 정밀도와 학습 범위, 옵티마이저 갱신 순서 및 재개 형식을 유지하기 위한 선택이다.
