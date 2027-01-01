'use client';

import Card from '@/components/Card';
import type { AnimaOptimizationConfig, ProcessConfig } from '@/types';
import { animaDepth, animaLoopError, defaultAnimaLoop, jointFamily, loopProfile, supportsReduction, trainingLabel } from '@/utils/animaLoop';
import { defaultAnimaOptimizations, animaOptimizationError } from '@/utils/animaOptimizations';
import { resolveTopK, topkError, topkStop, targetsFor } from '@/utils/topkLora';

type Props = {
  processConfig: ProcessConfig;
  onChange: (value: AnimaOptimizationConfig) => void;
};

export default function AnimaOptimizations({ processConfig: proc, onChange }: Props) {
  const depth = animaDepth(proc.model?.arch);
  if (!depth) return null;
  const family = jointFamily(proc.model.arch);
  const label = trainingLabel(proc.model.arch);
  const moss = family === 'moss_image';
  const reducible = supportsReduction(proc.model.arch);
  const cfg = { ...defaultAnimaOptimizations, ...(family ? { fuse_qkv: false } : {}), ...proc.train.anima_optimizations };
  const update = (patch: Partial<AnimaOptimizationConfig>) => onChange({ ...cfg, ...patch });
  const error = animaOptimizationError(proc);
  const model = proc.model;
  const custom = proc.train.attention_backend && proc.train.attention_backend !== 'native';
  const noPacking = !!family && !!(model.low_vram || model.quantize);
  const fallback = custom || (!family && (model.low_vram || model.quantize)) || model.layer_offloading ||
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
  const lokrDora = lokr && !!net?.use_dora;
  const topk = resolveTopK(net);
  const dora = !topk && net?.nora !== 'continuous' && (net?.type?.toLowerCase() === 'dora' ||
    (net?.type?.toLowerCase() === 'lora' && !!net?.use_dora));
  const validTopK = !!topk && !topkError(proc) && (net?.type === 'topklora' || lokrDora);
  const topkMlp = validTopK && (topk?.target === 'attn_mlp' || topk?.target === 'all_linear') &&
    !net?.network_kwargs?.exclude_layer_groups?.includes('mlp');
  const anneal = topk && (totalSteps === null
    ? topk.k_start !== topk.k && topk.anneal_fraction > 0
    : topkStop(topk, totalSteps) > 0);
  const regularLora = net?.type?.toLowerCase() === 'lora' && !net.use_dora && !net.topk_lora &&
    (net.linear ?? 4) <= 256 && net.nora !== 'continuous';
  let rsAdapter = '';
  if (validTopK) rsAdapter = lokrDora ? 'LoKr + DoRA + TopKLoRA' : 'TopKLoRA';
  else if (!topk && lokrDora) rsAdapter = 'LoKr + DoRA';
  else if (!topk && lokr) rsAdapter = 'LoKr';
  else if (dora) rsAdapter = 'DoRA';
  else if (regularLora) rsAdapter = 'LoRA';
  const loop = { ...defaultAnimaLoop, ...proc.train.anima_loop };
  const { extra, calls, total, maxExits } = loopProfile(loop, depth);
  const reduced = cfg.fold_mode !== 'off';
  // Half-open ranges of original block indices at the same grid resolution.
  const gridCalls = (...spans: [number, number][]) => {
    const count = (first: number, end: number) => spans.reduce((n, [lo, hi]) =>
      n + Math.max(0, Math.min(end, hi) - Math.max(first, lo)), 0);
    return calls(count(0, depth), count(loop.first_block, loop.last_block + 1), count(loop.last_block + 1, depth));
  };
  const scale = moss ? 1.5 : 1;
  const [a, b, c, d] = [2, 4, 22, 26].map(n => n * scale);
  const rsUnsupported = !reducible ||
    !rsAdapter || proc.train.train_text_encoder || proc.train.train_unet === false ||
    (proc.train.dtype && !['bf16', 'bfloat16'].includes(proc.train.dtype));
  const replayCompile = model.compile && model.block_compile && cfg.dynamic_sequence &&
    model.compile_dynamic !== false && (model.compile_mode ?? 'default') === 'default';
  const selectedRS = [cfg.rs_memory, cfg.rs_memory && cfg.rs_replay, cfg.rs_lora, cfg.rs_norm].filter(Boolean).length;
  const allRS = selectedRS === 4;
  return (
    <Card title={`${label} · 학습 가속`} toggled={cfg.enabled} onToggle={enabled => update({ enabled })}>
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
            ['fuse_qkv', family ? '고정 가중치 QKV 통합 · GQA' : '고정 가중치 QKV / KV 통합'],
            ['dynamic_sequence', family ? '블록 컴파일 시 이미지·텍스트·참조 시퀀스 길이를 동적으로 처리' : '블록 컴파일 시 이미지 토큰 길이만 동적으로 처리'],
            ['fast_lokr', 'Full LoKr + DoRA 연산 최적화'],
            ['cache_conditioning', family ? '텍스트 인코더 출력 캐시' : 'Qwen + LLM Adapter 최종 조건 캐시'],
          ] as const).filter(([key]) => !moss || key !== 'fuse_qkv').map(([key, label]) => (
            <label key={key} className="flex items-center gap-2">
              <input type="checkbox" checked={key === 'fuse_qkv' && noPacking ? false : cfg[key]} disabled={key === 'fuse_qkv' && noPacking}
                onChange={e => update({ [key]: e.target.checked })} />
              {label}
            </label>
          ))}
        </div>
        <fieldset className="flex flex-col gap-2 border-t border-gray-700 pt-3 md:col-span-2">
          <legend className="pr-3 text-sm font-medium">
            RS 가속 · {family ? label : 'Anima Base'}{rsAdapter && ` · ${rsAdapter}`}
          </legend>
          {topk && !rsUnsupported && (
            <div className="rounded-md border border-gray-700 bg-gray-950/40 px-3 py-2 text-xs leading-5 text-gray-300" aria-live="polite">
              <p className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
                <span className="font-medium text-gray-100">{targetsFor(model.arch)[topk.target]}</span>
                <span className="tabular-nums">
                  {`Rank ${topk.rank} · K ${anneal ? `${topk.k_start} → ` : ''}${topk.k} · ${topk.gradient === 'ste' ? 'STE' : 'Hard'}`}
                </span>
                {!loop.enabled && <span>{`RS ${selectedRS}/4 선택`}</span>}
              </p>
              <p>
                {lokrDora
                  ? '선택한 레이어에는 TopKLoRA를 적용하고 나머지 학습 대상에는 LoKr + DoRA를 적용합니다.'
                  : '선택한 레이어만 학습합니다. Full LoKr + DoRA 연산 최적화는 사용하지 않습니다.'}
              </p>
            </div>
          )}
          {loop.enabled && !rsUnsupported && !animaLoopError(proc) && (
            <div
              className="rounded-md border border-blue-800/60 bg-blue-950/30 px-3 py-2 text-xs leading-5 text-blue-200"
              aria-live="polite"
            >
              <p className="flex flex-wrap items-center justify-between gap-x-2 font-medium">
                <span>{extra ? `${label} Loop 적용 시 블록 호출 ${depth} → ${total(depth)}회` : `${label} Loop · 현재 설정에서는 반복 없음`}</span>
                <span className="tabular-nums">{`RS ${selectedRS}/4 선택`}</span>
              </p>
              {reduced && (
                <p className="tabular-nums">
                  {cfg.fold_mode === 'fold' ? 'Fold' : 'Route'}
                  {` · 전체 토큰 ${gridCalls([0, a], [d, depth])}회 · 약 1/4 토큰 ${gridCalls([a, b], [c, d])}회 · 약 1/16 토큰 ${gridCalls([b, c])}회`}
                </p>
              )}
              {maxExits > 0 && (
                <p>{`중간 예측 최대 ${maxExits}개에 필요한 뒤쪽 블록의 호출도 합산합니다. 중간 손실은 반복 대상에만 적용합니다.`}</p>
              )}
              {extra > 0 && loop.backprop_passes > 0 && loop.backprop_passes < loop.passes && (
                <p>{`반복 대상은 마지막 최대 ${loop.backprop_passes}회만 역전파합니다. 순전파만 수행하는 호출은 체크포인트와 어텐션 캐시에서 제외합니다.`}</p>
              )}
              {extra > 0 && (!reduced || !cfg.fold_direct) && (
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
                {lokr || dora || topk ? '첫 기울기 누적 구간은 기존 설정을 사용합니다. ' : '첫 순전파는 기존 설정을 사용합니다. '}
                이후 버킷과 배치별로 메모리가 남으면
                설정한 비율보다 적은 블록을 재계산합니다. 메모리가 빠듯하면 여유량을 높이세요.
              </p>
              {(proc.train.gradient_checkpointing === false || cfg.attention === 'native') && (
                <p className="text-xs text-amber-300">자동 조절에는 Gradient Checkpointing과 Flash 또는 cuDNN 어텐션이 필요합니다.</p>
              )}
              <label className="flex items-center gap-2">
                <input type="checkbox" name="rs_replay" checked={cfg.rs_replay} onChange={e => update({ rs_replay: e.target.checked })} />
                {family ? '체크포인트에서 Joint Attention 결과 재사용' : '체크포인트에서 셀프 어텐션 결과 재사용'}
              </label>
              <p className={`text-xs leading-5 ${cfg.rs_replay && !replayCompile ? 'text-amber-300' : 'text-gray-400'}`}>
                {cfg.rs_replay && !replayCompile && '현재 설정에서는 셀프 어텐션 재사용을 건너뜁니다. '}
                기본 모드의 동적 블록 컴파일과 어댑터 드롭아웃 0이 필요합니다. 첫 컴파일 시간이 늘어날 수 있습니다.
              </p>
            </>
          )}
          <label className="flex items-center gap-2">
            <input type="checkbox" name="rs_lora" checked={cfg.rs_lora} onChange={e => update({ rs_lora: e.target.checked })} />
            {validTopK ? (lokrDora ? 'TopKLoRA 및 LoKr + DoRA 중간값 절약' : 'TopKLoRA 중간값 절약')
              : lokrDora ? (family ? 'LoKr + DoRA 중간값 절약 · 역전파 때 가중치와 게이트 활성값 복원' : 'LoKr + DoRA 중간값 절약 · 역전파 때 가중치와 GELU 출력 복원')
              : lokr && !topk ? 'LoKr 중간값 절약 · 역전파 때 인자별 행렬곱 복원'
              : dora ? 'DoRA 중간값 절약 · 역전파 때 어댑터 출력 복원'
              : regularLora ? (family ? 'LoRA 중간값 절약 · MLP 게이트 활성값 복원' : 'LoRA 중간값 절약 · 지원 시 Triton으로 MLP 연산 통합') : '어댑터 중간값 절약'}
          </label>
          {topk && !rsUnsupported && cfg.rs_lora && (
            <p className="text-xs leading-5 text-gray-400">
              {topk.k === topk.rank
                ? 'K가 Rank와 같아 모든 특징을 통과시킵니다. 이 경우 선택 마스크를 만들지 않습니다.'
                : topk.gradient === 'ste'
                ? '토큰별 선택 마스크를 보관하고 STE에 필요한 softmax는 역전파 때 계산합니다.'
                : 'Hard 방식은 역전파에 필요한 선택 결과를 불리언 마스크로 보관합니다.'}
              {lokrDora && ' LoKr + DoRA는 역전파 때 가중치를 복원합니다.'}
              {topkMlp && family && ` MLP의 ${moss ? 'SiTU' : 'SwiGLU'} 중간값은 역전파 때 복원합니다.`}
              {topkMlp && !family && (topk.rank <= 128
                ? ' MLP의 두 투영이 사전 검사를 통과하면 Triton으로 연산을 통합합니다.'
                : ' Rank 128을 넘는 MLP는 PyTorch로 GELU 출력을 복원합니다.')}
            </p>
          )}
          <label className="flex items-center gap-2">
            <input type="checkbox" name="rs_norm" checked={cfg.rs_norm} onChange={e => update({ rs_norm: e.target.checked })} />
            Q/K 정규화와 RoPE 통합 · Triton
          </label>
          <p className="text-xs leading-5 text-gray-400">
            {validTopK
              ? 'VRAM은 선택한 레이어와 전체 Rank, 이미지·텍스트 토큰 수를 기준으로 계산합니다.'
              : lokrDora
              ? '선택한 레이어의 크기로 VRAM을 계산합니다. Full LoKr는 검사 통과 시 Triton으로 역전파 연산을 통합하고, 분해형은 PyTorch로 중간값을 복원합니다.'
              : `${family ? depth + '블록 ' + label : '28블록 Anima Base'} · BF16에서 LoRA, LoKr, DoRA, LoKr + DoRA, TopKLoRA 및 LoKr + DoRA + TopKLoRA를 지원합니다.`}
            {lokr && !net?.use_dora && topk && ' 혼합형에서 RS를 사용하려면 Target에서 Use DoRA · LoKr를 켜세요.'}
          </p>
          {(cfg.rs_lora || cfg.rs_memory || cfg.rs_norm) && rsUnsupported && (
            <p className="text-xs text-amber-300">현재 모델, 어댑터 또는 학습 설정에서는 RS 가속을 건너뜁니다.</p>
          )}
        </fieldset>
        {(reducible || cfg.fold_mode !== 'off') && (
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
                    <option value="fold" disabled={!reducible}>Fold · 이웃 토큰 평균</option>
                    <option value="route" disabled={!reducible}>Route · 무작위 토큰 선택</option>
                  </select>
                </label>
                {cfg.fold_mode !== 'off' && (
                  <p className="text-xs leading-5 text-gray-400">
                    {cfg.fold_mode === 'fold'
                      ? `2×2 영역을 두 번 접어 중앙 ${c - b}개 블록을 계산한 뒤 변화량을 원래 위치에 더합니다.`
                      : '두 번에 걸쳐 토큰의 1/4씩을 선택합니다. 나머지는 중간 블록을 건너뛰고 원래 위치로 돌아갑니다.'}
                    {loop.enabled && (cfg.fold_mode === 'fold'
                      ? ' 루프가 축소·복원 경계를 지나면 각 블록에 맞게 토큰 수를 조절합니다.'
                      : ' 같은 순전파 안에서 루프 반복과 역전파에 동일한 토큰 위치를 사용합니다.')}
                  </p>
                )}
              </div>
              {cfg.fold_mode === 'off' ? (
                <p className="self-center text-xs leading-5 text-gray-400">
                  {loop.enabled
                    ? `${label} Loop와 함께 Fold 또는 Route를 선택할 수 있습니다. 현재는 전체 토큰으로 학습합니다.`
                    : `${family ? label : 'Anima Base'}의 중간 블록에서만 이미지 토큰 수를 줄입니다. 샘플 생성과 검증에는 전체 토큰을 사용합니다.`}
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
                      {cfg.rs_memory && !cfg.fold_direct
                        ? 'RS가 축소 구간에서도 각 블록의 토큰 수와 반복 횟수에 맞춰 재계산을 조절합니다.'
                        : '끄면 기존 해상도별 체크포인팅 비율을 따릅니다. 켜면 VRAM을 더 사용합니다.'}
                      {cfg.fold_direct && (net?.use_dora || net?.type === 'lokr') && ' LoKr·DoRA는 재계산 유지를 권장합니다.'}
                    </p>
                    {cfg.rs_memory && cfg.fold_direct && (
                      <p role="status" className="text-xs leading-5 text-amber-300">
                        축소 구간에서는 RS 자동 조절과 셀프 어텐션 재사용을 건너뜁니다. RS 4종을 함께 쓰려면 재계산 생략을 꺼 주세요.
                      </p>
                    )}
                  </div>
                )}
                <p role="note" className="rounded border border-amber-400/30 bg-amber-400/5 px-3 py-2 text-xs leading-5 text-amber-200">
                  {family && '학습 이미지 토큰만 줄이고 텍스트와 참조 이미지는 유지합니다. '}
                  학습 방향이 달라져 원본 모델에서 결과가 나빠질 수 있습니다. 샘플 생성과 검증에는 전체 토큰을 사용합니다.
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
              {family && ` BF16 512토큰 기준으로 캡션 하나당 약 ${moss ? 4 : 30} MiB를 사용합니다. 캡션 변형 수와 디스크 여유를 확인하세요.`}
            </p>
          </>
        )}
      </div>
      {fallback ? (
        <p className="text-xs text-amber-300">{family
          ? '레이어 오프로딩, 전체 모델 컴파일 또는 별도 어텐션 설정이 켜져 있어 어텐션과 RS 가속을 건너뜁니다.'
          : '양자화, 오프로딩, Low VRAM, 전체 모델 컴파일 또는 별도 어텐션 설정을 유지하기 위해 어텐션과 RS 가속은 건너뜁니다.'}</p>
      ) : noPacking ? (
        <p className="text-xs text-gray-400">
          {moss ? 'MOSS-Image는 QKV가 이미 통합되어 있습니다.' : '양자화 또는 Low VRAM 사용 시 추가 QKV 통합을 끕니다.'}
          {' '}기존 가중치 형식을 유지하며 양자화된 층의 임시 메모리도 고려합니다. 실제 가속 적용 여부는 학습 로그에서 확인하세요.
        </p>
      ) : (
        <p className="text-xs text-gray-400">
          {moss ? 'MOSS-Image는 QKV가 이미 통합되어 있습니다.' : 'QKV 통합은 추가 VRAM을 사용합니다.'} 블록 컴파일은 기존 설정을 따릅니다.
        </p>
      )}
      {error && <p role="alert" className="text-sm text-red-400">{error}</p>}
    </Card>
  );
}
