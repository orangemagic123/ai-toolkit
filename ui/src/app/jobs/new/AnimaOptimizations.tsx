'use client';

import Card from '@/components/Card';
import type { AnimaOptimizationConfig, ProcessConfig } from '@/types';
import { animaDepth, animaLoopError, defaultAnimaLoop, extraLoopCalls } from '@/utils/animaLoop';
import { defaultAnimaOptimizations, animaOptimizationError } from '@/utils/animaOptimizations';

type Props = {
  processConfig: ProcessConfig;
  onChange: (value: AnimaOptimizationConfig) => void;
};

export default function AnimaOptimizations({ processConfig: proc, onChange }: Props) {
  if (!animaDepth(proc.model?.arch)) return null;
  const cfg = { ...defaultAnimaOptimizations, ...proc.train.anima_optimizations };
  const update = (patch: Partial<AnimaOptimizationConfig>) => onChange({ ...cfg, ...patch });
  const error = animaOptimizationError(proc);
  const model = proc.model;
  const custom = proc.train.attention_backend && proc.train.attention_backend !== 'native';
  const fallback = custom || model.low_vram || model.quantize || model.layer_offloading ||
    (model.compile && !model.block_compile);
  const net = proc.network;
  const totalSteps = proc.train.train_duration_unit === 'epochs' ? null : (proc.train.steps ?? 1000);
  const tail = cfg.fold_dense_tail;
  const validTail = Number.isInteger(tail) && tail >= 0 && (totalSteps === null || tail < totalSteps);
  let schedule = '0이면 마지막 스텝까지 축소합니다.';
  if (!validTail) schedule = '전체 학습 스텝 수보다 작은 정수를 입력하세요.';
  else if (tail && totalSteps === null) schedule = '에포크를 스텝으로 환산한 뒤 마지막 구간에 전체 토큰을 사용합니다.';
  else if (tail && totalSteps !== null)
    schedule = `총 ${totalSteps}스텝 중 처음 ${totalSteps - tail}스텝은 축소하고, 마지막 ${tail}스텝은 전체 토큰을 사용합니다.`;
  const lokr = net?.type?.toLowerCase() === 'lokr';
  const lokrDora = lokr && !!net?.use_dora && !net?.topk_lora;
  const regularLora = net?.type?.toLowerCase() === 'lora' && !net.use_dora && !net.topk_lora &&
    (net.linear ?? 4) <= 256 && net.nora !== 'continuous';
  const loop = { ...defaultAnimaLoop, ...proc.train.anima_loop };
  const extra = extraLoopCalls(loop);
  const rsUnsupported = animaDepth(model.arch) !== 28 ||
    !(regularLora || lokrDora) || proc.train.train_text_encoder || proc.train.train_unet === false ||
    (proc.train.dtype && !['bf16', 'bfloat16'].includes(proc.train.dtype));
  const replayCompile = model.compile && model.block_compile && cfg.dynamic_sequence &&
    model.compile_dynamic !== false && (model.compile_mode ?? 'default') === 'default';
  const selectedRS = [cfg.rs_memory, cfg.rs_memory && cfg.rs_replay, cfg.rs_lora, cfg.rs_norm].filter(Boolean).length;
  const allRS = selectedRS === 4;
  return (
    <Card title="Anima · 학습 가속" toggled={cfg.enabled} onToggle={enabled => update({ enabled })}>
      <div className="grid gap-3 py-2 text-sm text-gray-200 md:grid-cols-2">
        <label className="flex flex-col gap-1">
          DiT 어텐션
          <select
            className="rounded border border-gray-700 bg-gray-950 p-2"
            value={cfg.attention}
            onChange={e => update({ attention: e.target.value as AnimaOptimizationConfig['attention'] })}
          >
            <option value="auto">자동 · Linux에서 Flash 우선</option>
            <option value="native">PyTorch SDPA 기본 선택</option>
            <option value="flash">PyTorch Flash SDPA</option>
            <option value="cudnn">cuDNN SDPA</option>
          </select>
        </label>
        <div className="flex flex-col gap-2">
          {([
            ['fuse_qkv', '고정 가중치 QKV / KV 통합'],
            ['dynamic_sequence', '블록 컴파일 시 이미지 토큰 길이만 동적으로 처리'],
            ['fast_lokr', 'Full LoKr + DoRA 연산 최적화'],
            ['cache_conditioning', 'Qwen + LLM Adapter 최종 조건 캐시'],
          ] as const).map(([key, label]) => (
            <label key={key} className="flex items-center gap-2">
              <input type="checkbox" checked={cfg[key]} onChange={e => update({ [key]: e.target.checked })} />
              {label}
            </label>
          ))}
        </div>
        <fieldset className="flex flex-col gap-2 border-t border-gray-700 pt-3 md:col-span-2">
          <legend className="pr-3 text-sm font-medium">
            RS 가속 · Anima Base{lokrDora ? ' · LoKr + DoRA' : regularLora ? ' · LoRA' : ''}
          </legend>
          {loop.enabled && !rsUnsupported && !animaLoopError(proc) && (
            <div
              className="rounded-md border border-blue-800/60 bg-blue-950/30 px-3 py-2 text-xs leading-5 text-blue-200"
              aria-live="polite"
            >
              <p className="flex flex-wrap items-center justify-between gap-x-2 font-medium">
                <span>{extra ? `Anima Loop 적용 시 블록 호출 28 → ${28 + extra}회` : 'Anima Loop · 현재 설정에서는 반복 없음'}</span>
                <span className="tabular-nums">{`RS ${selectedRS}/4 선택`}</span>
              </p>
              {extra > 0 && (
                <p>자동 조절을 켜면 한 장만 반복해도 배치 전체의 메모리를 계산합니다. 재사용 대상으로 선택된 호출은 셀프 어텐션 결과를 따로 보관합니다.</p>
              )}
            </div>
          )}
          {!rsUnsupported && (
            <button
              type="button" name="rs_all"
              className="self-start rounded border border-gray-600 px-3 py-1 text-xs hover:bg-gray-800"
              onClick={() => update({ rs_memory: !allRS, rs_replay: !allRS, rs_lora: !allRS, rs_norm: !allRS })}
            >
              {allRS ? 'RS 4종 끄기' : 'RS 4종 켜기'}
            </button>
          )}
          <label className="flex items-center gap-2">
            <input type="checkbox" name="rs_memory" checked={cfg.rs_memory} onChange={e => update({ rs_memory: e.target.checked })} />
            여유 VRAM에 맞춰 블록 재계산 줄이기
          </label>
          {cfg.rs_memory && (
            <>
              <label className="flex flex-col gap-1">
                남겨 둘 VRAM 목표 (MiB)
                <input className="rounded border border-gray-700 bg-gray-950 p-2" type="number"
                  name="rs_reserve_mib" min={0} max={1048576} step={1} required value={cfg.rs_reserve_mib}
                  onChange={e => update({ rs_reserve_mib: Number(e.target.value) })} />
              </label>
              <p className="text-xs leading-5 text-gray-400">
                {lokrDora ? '첫 기울기 누적 구간은 기존 설정을 사용합니다. ' : '첫 순전파는 기존 설정을 사용합니다. '}
                이후 버킷과 배치별로 메모리가 남으면
                설정한 비율보다 적은 블록을 재계산합니다. 메모리가 빠듯하면 여유량을 높이세요.
              </p>
              {(proc.train.gradient_checkpointing === false || cfg.attention === 'native') && (
                <p className="text-xs text-amber-300">자동 조절에는 Gradient Checkpointing과 Flash 또는 cuDNN 어텐션이 필요합니다.</p>
              )}
              <label className="flex items-center gap-2">
                <input type="checkbox" name="rs_replay" checked={cfg.rs_replay} onChange={e => update({ rs_replay: e.target.checked })} />
                체크포인트에서 셀프 어텐션 결과 재사용
              </label>
              <p className={`text-xs leading-5 ${cfg.rs_replay && !replayCompile ? 'text-amber-300' : 'text-gray-400'}`}>
                {cfg.rs_replay && !replayCompile && '현재 설정에서는 셀프 어텐션 재사용을 건너뜁니다. '}
                기본 모드의 동적 블록 컴파일과 어댑터 드롭아웃 0이 필요합니다. 첫 컴파일 시간이 늘어날 수 있습니다.
              </p>
            </>
          )}
          <label className="flex items-center gap-2">
            <input type="checkbox" name="rs_lora" checked={cfg.rs_lora} onChange={e => update({ rs_lora: e.target.checked })} />
            {lokrDora ? 'LoKr + DoRA 중간값 절약 · 역전파 때 가중치와 GELU 출력 복원'
              : regularLora ? 'LoRA 중간값 절약 · 지원 시 Triton으로 MLP 연산 통합' : '어댑터 중간값 절약'}
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" name="rs_norm" checked={cfg.rs_norm} onChange={e => update({ rs_norm: e.target.checked })} />
            Q/K 정규화와 RoPE 통합 · Triton
          </label>
          <p className="text-xs leading-5 text-gray-400">
            {lokrDora
              ? '선택한 레이어의 크기로 VRAM을 계산합니다. Full LoKr는 검사 통과 시 Triton으로 역전파 연산을 통합하고, 분해형은 PyTorch로 중간값을 복원합니다.'
              : '28블록 Anima Base · BF16 일반 LoRA 또는 LoKr + DoRA에서 사용할 수 있습니다.'}
            {lokr && !net?.use_dora && !net?.topk_lora && ' Target에서 Use DoRA를 켜세요.'}
          </p>
          {(cfg.rs_lora || cfg.rs_memory || cfg.rs_norm) && rsUnsupported && (
            <p className="text-xs text-amber-300">현재 모델, 어댑터 또는 학습 설정에서는 RS 가속을 건너뜁니다.</p>
          )}
        </fieldset>
        {(animaDepth(model.arch) === 28 || cfg.fold_mode !== 'off') && (
          <fieldset className="min-w-0 space-y-3 border-t border-gray-700 pt-3 md:col-span-2">
            <legend className="pr-3 text-sm font-medium">
              이미지 토큰 축소{' '}
              <span className="ml-1 rounded bg-amber-400/10 px-1.5 py-0.5 text-xs text-amber-300">실험</span>
            </legend>
            <div className="grid gap-3 md:grid-cols-2 md:gap-5">
              <div className="min-w-0 space-y-2">
                <label className="flex flex-col gap-1">
                  학습 방식
                  <select
                    name="fold_mode"
                    className="w-full rounded border border-gray-700 bg-gray-950 p-2"
                    value={cfg.fold_mode}
                    onChange={e => update({ fold_mode: e.target.value as AnimaOptimizationConfig['fold_mode'] })}
                  >
                    <option value="off">끄기 · 전체 토큰</option>
                    <option value="fold" disabled={loop.enabled}>Fold · 이웃 토큰 평균</option>
                    <option value="route" disabled={loop.enabled}>Route · 무작위 토큰 선택</option>
                  </select>
                </label>
                {cfg.fold_mode !== 'off' && (
                  <p className="text-xs leading-5 text-gray-400">
                    {cfg.fold_mode === 'fold'
                      ? '2×2 영역을 두 번 접어 중앙 18개 블록을 계산한 뒤 변화량을 원래 위치에 더합니다.'
                      : '두 번에 걸쳐 토큰의 1/4씩을 선택합니다. 나머지는 중간 블록을 건너뛰고 원래 위치로 돌아갑니다.'}
                  </p>
                )}
              </div>
              {cfg.fold_mode === 'off' ? (
                <p className="self-center text-xs leading-5 text-gray-400">
                  {loop.enabled
                    ? 'Anima Loop를 사용하는 동안에는 전체 토큰으로 학습합니다. Fold와 Route를 사용하려면 루프를 꺼 주세요.'
                    : 'Anima Base의 중간 블록에서만 이미지 토큰 수를 줄입니다. 샘플 생성과 검증에는 전체 토큰을 사용합니다.'}
                </p>
              ) : (
                <div className="min-w-0 space-y-2">
                  <label className="flex flex-col gap-1">
                    마지막 전체 토큰 학습 스텝 수
                    <input
                      name="fold_dense_tail"
                      type="number"
                      min={0}
                      max={totalSteps === null ? 2147483647 : Math.max(0, totalSteps - 1)}
                      step={1}
                      required
                      className="w-full rounded border border-gray-700 bg-gray-950 p-2"
                      value={cfg.fold_dense_tail}
                      onChange={e => update({ fold_dense_tail: Number(e.target.value) })}
                    />
                  </label>
                  <p aria-live="polite" className="text-xs leading-5 text-gray-400">{schedule}</p>
                  {totalSteps !== null && validTail && tail > 0 && (
                    <div aria-hidden="true" className="flex h-1 overflow-hidden rounded-full bg-gray-500">
                      <div className="bg-blue-500" style={{ width: `${100 * (1 - tail / totalSteps)}%` }} />
                    </div>
                  )}
                </div>
              )}
            </div>
            {cfg.fold_mode !== 'off' && (
              <>
                {proc.train.gradient_checkpointing === false ? (
                  <p className="text-xs leading-5 text-amber-300">
                    Gradient Checkpointing이 꺼져 있어 블록을 재계산하지 않습니다. VRAM이 부족하면 켜 주세요.
                  </p>
                ) : (
                  <div className="space-y-1">
                    <label className="flex items-center gap-2">
                      <input type="checkbox" name="fold_direct" checked={cfg.fold_direct}
                        onChange={e => update({ fold_direct: e.target.checked })} />
                      축소 구간에서 블록 재계산 생략
                    </label>
                    <p className="text-xs leading-5 text-gray-400">
                      끄면 기존 해상도별 체크포인팅 비율을 따릅니다. 켜면 속도를 우선하고 VRAM을 더 사용합니다.
                      {cfg.rs_memory && ' RS 자동 조절은 전체 토큰 구간에 적용됩니다.'}
                      {cfg.fold_direct && (net?.use_dora || net?.type === 'lokr') && ' LoKr·DoRA는 재계산 유지를 권장합니다.'}
                    </p>
                  </div>
                )}
                <p role="note" className="rounded border border-amber-400/30 bg-amber-400/5 px-3 py-2 text-xs leading-5 text-amber-200">
                  학습 방향이 달라져 원본 Anima에서 결과가 나빠질 수 있습니다. 샘플 생성과 검증에는 전체 토큰을 사용합니다.
                </p>
              </>
            )}
          </fieldset>
        )}
        {cfg.cache_conditioning && (
          <>
            <label className="flex flex-col gap-1">
              셔플 · 태그 드롭아웃 · 랜덤 트리거 변형 수
              <input type="number" className="rounded border border-gray-700 bg-gray-950 p-2"
                value={cfg.caption_variants} min={1} max={32} step={1}
                onChange={e => update({ caption_variants: Number(e.target.value) })} />
            </label>
            <label className="flex flex-col gap-1">
              캡션 캐시 배치 크기
              <input type="number" className="rounded border border-gray-700 bg-gray-950 p-2"
                value={cfg.cache_batch_size} min={1} max={32} step={1}
                onChange={e => update({ cache_batch_size: Number(e.target.value) })} />
            </label>
            <p className="text-xs leading-5 text-gray-400 md:col-span-2">
              모든 데이터셋에 텍스트 캐시를 적용합니다. 각 캡션 종류와 길이별로 변형을 미리 만들어
              반복 선택하므로 첫 준비 시간과 디스크 사용량이 늘어납니다. 매번 새로 섞으려면 캐시를 끄세요.
              캐시 배치 크기는 학습 배치와 무관하며 VRAM 부족 시 자동으로 줄어듭니다.
            </p>
          </>
        )}
      </div>
      {fallback ? (
        <p className="text-xs text-amber-300">양자화, 오프로딩, Low VRAM, 전체 모델 컴파일 또는 별도 어텐션 설정을 유지하기 위해 어텐션과 RS 가속은 건너뜁니다.</p>
      ) : (
        <p className="text-xs text-gray-400">QKV 통합은 추가 VRAM을 사용합니다. 블록 컴파일은 기존 설정을 따릅니다.</p>
      )}
      {error && <p role="alert" className="text-sm text-red-400">{error}</p>}
    </Card>
  );
}
