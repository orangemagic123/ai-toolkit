# Anima 학습 가속과 Vast.ai 사용법

기존 작업은 그대로 유지된다. Anima 또는 Anima-2.9B 작업에서 **Anima · 학습 가속**을 켜면 새 경로를 사용한다. 체크포인트 키, 네트워크 종류, 해상도, 학습률, 배치 수, 그래디언트 누적과 체크포인팅 설정은 자동으로 바꾸지 않는다.

## Vast.ai에서 시작하기

새 인스턴스에서는 아래 명령으로 이 저장소의 `main`을 새 폴더에 설치한다. 기존 설치를 사용하는 경우에는 현재 폴더와 가상환경을 유지하고, 아래의 업데이트 절차를 따른다.

```bash
cd /workspace &&
git clone --branch main https://github.com/orangemagic123/ai-toolkit.git ai-toolkit-anima &&
cd ai-toolkit-anima &&
python3 -m manager install &&
python3 -m manager launch
```

기존 설치를 업데이트하려면 학습을 마치고 UI를 종료한다. 작업 폴더에서 `git remote -v`로 `origin`이 이 저장소인지 확인한다. 로컬 변경 사항을 백업하고 `main` 브랜치에서 다음 명령을 실행한다.

```bash
git pull --ff-only origin main &&
python3 -m manager sync &&
python3 -m manager launch
```

설치에는 인터넷 연결이 필요하다. 모델 접근 권한은 기존 Hugging Face 설정을 따른다. UI는 인스턴스의 보안 접속 경로로 8675 포트에 연결한다. 설치 방법은 [Manager 안내](../manager/README.md)에서 확인할 수 있다.

기본 가속과 함께 쓸 수 있는 옵션은 [Anima Base의 RS 가속](./anima-rs-ko.md)과 [이미지 토큰 축소 GUI](./anima-fold-gui-ko.md)에 따로 정리했다. 토큰 축소는 학습 결과에 영향을 주는 실험 기능이다.

## 가속 설정 고르기

- **먼저** 모델의 Quantize, Low VRAM, Layer Offloading을 확인한다. 해당 기능이나 전체 모델 컴파일, 별도 Attention Backend가 지정되어 있으면 기존 구현을 우선한다. 가속하려면 GPU 여유가 있을 때만 이 설정을 해제하고 Attention Backend를 Native로 둔다.
- **오래 학습할 때** 기본 UI에서 Compile Model을 켜면 블록 단위 컴파일도 함께 설정된다. 고급 설정이나 기존 YAML은 `model.compile`과 `model.block_compile`이 둘 다 true인지 확인한다. 짧은 테스트는 컴파일 준비 시간이 더 길 수 있다. Linux CUDA용 PyTorch에 포함된 Flash SDPA를 먼저 검사하며 외부 flash-attn 패키지를 따로 설치할 필요가 없다.
- **캡션에 맞게 캐시를 고른다.** 기존에 고정 캡션으로 Cache Text Embeddings를 쓰고 있었다면 그대로 시작한다. Qwen + LLM Adapter 최종 조건 캐시는 텍스트 계산을 더 줄이는 대신 별도 전처리 시간이 든다. 매번 동적으로 태그를 섞으려면 두 캐시 모두 끈다. 제한된 셔플 후보를 반복 사용해도 되는 긴 작업은 최종 조건 캐시를 켜서 비교한다.
- **VRAM 조정**은 해상도별로 진행한다. 예제는 1024에서 50%, 1536에서 100% 체크포인팅으로 시작한다. 가장 큰 버킷까지 여유가 있으면 1024를 0%로 내려서 재측정한다. 메모리가 부족하면 해당 해상도를 100%로 올리고 QKV 통합을 꺼 본다. LoKr + DoRA와 배치가 큰 작업은 더 많은 메모리를 쓸 수 있다.

## CLI 설정

[예제 YAML](../config/examples/train_lora_anima_vast.yaml)은 MOSS JSON용 일반 LoRA rank 32다. 예제의 데이터 폴더, 학습량과 저장 주기를 수정한다. 기본 예제에서는 미리보기 생성을 껐다. 기존 작업을 유지하려면 아래 설정만 해당 작업의 train 안에 추가한다. 두 번째 train 키를 만들지 않는다.

```yaml
anima_optimizations:
  enabled: true
  attention: auto
  fuse_qkv: true
  dynamic_sequence: true
  fast_lokr: true
  cache_conditioning: false
  cache_batch_size: 8
  caption_variants: 4
```

새로 설치한 환경에서 작업 폴더 기준으로 다음 명령을 실행한다. 기존 venv를 사용하는 경우 .venv 대신 해당 경로를 쓴다.

```bash
.venv/bin/python scripts/benchmark_anima_training.py --compile --resolution 1024 896
.venv/bin/python run.py config/examples/train_lora_anima_vast.yaml
```

벤치마크는 합성 입력으로 Anima 크기의 Cosmos 블록 하나를 측정한다. 모델 가중치나 데이터셋을 다운로드하지 않는다. `--adapter lokr_dora`, `--checkpoint`, `--no-fusion`으로 비교할 수 있다. 같은 컴파일 조건에서는 orig-compile과 compiled를 비교한다. 실제 학습은 준비·저장·프리뷰를 제외한 구간에서 처리한 이미지 수를 경과 시간으로 나누어 비교한다. 여러 해상도가 있으면 같은 버킷 분포를 사용한다.

## 설정별 동작

| 항목 | 기본값 | 동작 |
|---|---|---|
| enabled | false | 끄면 기존 구현을 사용한다. |
| attention | auto | Linux에서 Flash, cuDNN 순으로 순전파와 역전파를 검사한다. Windows는 cuDNN 우선이다. 지원되지 않으면 native로 돌아간다. flash, cudnn, native로 직접 지정할 수도 있다. 마스크가 있는 호출과 미리보기는 기존 프로세서를 쓴다. |
| fuse_qkv | true | 고정된 Self Attention QKV와 Cross Attention KV를 각각 한 번에 곱한다. 어댑터는 각자 기존 모양과 파라미터를 유지한다. BF16에서 28블록 전체는 896 MiB, 40블록은 1280 MiB의 추가 메모리를 쓴다. DoRA 등 지원하지 않는 조합은 해당 그룹만 분리 계산한다. |
| dynamic_sequence | true | 블록 컴파일과 compile_dynamic이 켜져 있으면 이미 펼쳐진 이미지 토큰과 RoPE 길이에 동적 표시를 한다. 기본 컴파일 모드에서 TopKLoRA의 K 변경도 고정된 모양의 마스크로 처리한다. |
| fast_lokr | true | Full LoKr + DoRA 중 편향 없는 고정 Linear, rank dropout 없음, FP32 magnitude인 경우에만 적용한다. 크로네커 곱의 불필요한 단위 배율 연산을 줄이고 기존 정밀도와 분리한 노름 그래디언트를 유지한다. |
| cache_conditioning | false | 고정된 Qwen과 LLM Adapter의 출력을 디스크에 저장한다. 어댑터 학습 전용이다. 텍스트 인코더나 conditioner 학습, 이중 캡션을 쓸 때는 끈다. |
| cache_batch_size | 8 | 전처리에서 한 번에 계산할 캡션 수다. 1~32로 지정하며 학습 배치 크기는 유지된다. Low VRAM, 레이어 오프로딩, 왼쪽 패딩에서는 1개씩 처리한다. 전처리 중 CUDA 메모리가 부족하면 묶음을 절반으로 줄여 재시도한다. |
| caption_variants | 4 | 최종 조건 캐시에서 셔플, 태그 드롭아웃, 랜덤 트리거를 적용한 후보를 종류와 길이별로 1~32개 준비한다. 중복된 결과는 한 번만 저장한다. |

[RS 가속](./anima-rs-ko.md)은 별도로 켜는 네 가지 옵션이다. Anima Base에서 [이미지 토큰 축소와 Loop](./anima-fold-gui-ko.md)를 함께 사용할 수 있다. [LoKr + DoRA 설정 안내](./anima-lokr-rs-ko.md)에서 `fast_lokr`와 함께 사용하는 방법을 확인할 수 있다. [TopKLoRA 가속 안내](./anima-topk-rs-ko.md)에 단독형과 LoKr + DoRA 혼합형의 GUI 설정, Loop 설정과 로그 예시가 있다.

### 캐시와 호환성

- 기존 텍스트 캐시와 별도 키를 쓴다. 이미지 옆의 `_t_e_cache`에 실제 T5 길이만큼의 조건 텐서를 넣고 학습 시 뒤쪽의 0을 복원한다. 샘플 생성과 CFG 조합을 위해 기존 Qwen 출력과 토큰도 유지한다. GPU 연산 순서와 커널이 달라지므로 비트 단위로 같은 결과를 보장하지 않는다.
- 빈 캡션은 따로 계산해 재사용한다. 일반 캡션의 BF16 연산은 묶음 크기에 따라 반올림 결과가 달라진다. 개별 계산을 원하면 `cache_batch_size: 1`로 지정한다. 묶음 크기를 변경하면 별도 캐시를 만든다.
- `weighted` 등에서 사용하는 손실 가중치와 시그마는 이번 배치의 타임스텝을 뽑을 때 사용한 인덱스로 조회한다. 타임스텝, 스케줄 또는 인덱스가 바뀌면 원래 조회 방식을 사용한다.
- 기존 MOSS JSON의 종류와 길이 가중치는 계속 적용된다. 전체·보호 태그 드롭아웃과 DOP는 선택된 캡션에 대응한다. 캐시로 셔플하면 매번 무제한으로 새 조합을 만들던 방식과 학습 분포가 달라질 수 있다. 예를 들어 활성화한 MOSS 조합이 10개이고 변형이 4개면 이미지당 최대 40개에 드롭아웃과 DOP가 추가될 수 있다. 로컬 SSD와 충분한 여유 공간을 권장한다.
- 로그의 `[Anima] SDPA=`, `fused groups=`, `full LoKr+DoRA=`, `conditioning cache=`에서 실제 적용 상태를 확인한다. GPU나 버킷에서 특정 커널 문제가 나면 attention을 native로 바꾼다. 컴파일 문제는 Compile Model을 끄고 비교한다.
- 가속을 해제하면 새 캐시 파일을 삭제하지 않고 기존 캐시와 학습 경로를 다시 사용한다. 기존 학습의 seed, 스텝 및 옵티마이저 상태를 그대로 이어 가려면 처음부터 같은 설정으로 시작하는 것이 좋다.

### 인스턴스를 교체할 때

저장한 가중치와 함께 작업 폴더 전체를 복사한다. 파일명과 작업 이름을 유지하고 숨겨진 `.training_state` 폴더도 포함해야 해당 체크포인트와 짝이 맞는 학습 파라미터와 옵티마이저 상태를 복원할 수 있다. 동일한 데이터와 모델을 다시 쓰려면 데이터 폴더의 `_latent_cache`, `_t_e_cache`도 보관한다. 모델 파일 경로나 구성 등 캐시 키가 달라지면 다시 계산할 수 있다.

### 확인한 범위

로컬 Windows, RTX 5070 Ti 16GB, PyTorch 2.9.1+cu130, BF16, cuDNN SDPA에서 측정했다. Anima Base에 LoRA rank 32, AdamW, 배치 1, 누적 1, 1024×1024, 그래디언트 체크포인팅 100%를 사용했다. 실제 체크포인트와 합성 이미지 한 장, 고정 MOSS 캡션으로 각 25스텝을 학습했다. 양쪽 모두 잠재 표현 캐시와 블록 컴파일을 켰다. 초기 5스텝을 제외하고 GPU 동기화 후 20개 구간의 중앙값을 비교했다.

| 실험 | 스텝당 시간 | 같은 타임스텝 방식의 기존 경로 대비 처리량 |
|---|---:|---:|
| weighted, 기존 텍스트 캐시 | 1.330초 | 1.00배 |
| weighted, 학습 가속과 기존 텍스트 캐시 | 0.924초 | 1.44배 |
| weighted, 학습 가속과 최종 조건 캐시 | 0.911초 | 1.46배 |
| sigmoid, 기존 실시간 텍스트 인코딩 | 1.470초 | 1.00배 |
| sigmoid, 학습 가속과 최종 조건 캐시 | 0.964초 | 1.52배 |

weighted 실험에서 PyTorch의 최대 할당 메모리는 5.77 GiB에서 6.65 GiB로 늘었다. 기존 텍스트 캐시 대비 최종 조건 캐시의 추가 이득은 이 짧은 측정에서 약 1.4%였다. 별도 합성 MOSS 데이터에서 캐시 배치 크기 1과 8로 각각 64개를 만들었을 때, 토큰 ID와 마스크 및 빈 캡션 출력은 동일했다. 일반 캡션의 최종 조건 텐서는 상대 L2 오차가 최대 3.36%였다.

모델 로딩, 최초 캐시 준비, 컴파일, 미리보기, 저장 시간은 제외했다. 장기 학습 품질과 Vast.ai에서의 처리량은 측정하지 않았다. Linux에서의 커널, GPU 종류, LoKr·DoRA 구성, 버킷 분포에 따라 차이가 달라진다. 일반 LoRA와 Full LoKr + DoRA, Anima Loop, 40블록 Anima-2.9B와 TopKLoRA 조합에서 짧은 학습과 저장을 확인했다. 가속을 끈 25스텝 체크포인트에서 가속을 켜고 옵티마이저 상태를 복원해 28스텝까지 진행했다.

설계 참고 자료는 [anima_lora의 연산 최적화](https://github.com/sorryhyun/anima_lora/blob/main/docs/anima/structure/anima-optimizations.md)와 [컴파일 설계](https://github.com/sorryhyun/anima_lora/blob/main/docs/anima/optimizations/for_compile.md)다. ai-toolkit의 Diffusers 모델, 버킷, LoRA 포맷과 체크포인팅을 유지하도록 별도로 구현했다.
