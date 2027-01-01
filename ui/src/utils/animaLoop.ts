import type { AnimaLoopConfig, ProcessConfig } from '@/types';

export const defaultAnimaLoop: Required<AnimaLoopConfig> = {
  enabled: false,
  mode: 'layer',
  first_block: 10,
  last_block: 17,
  passes: 2,
  random_depth: false,
  min_passes: 1,
  backprop_passes: 0,
  input_injection: false,
  input_injection_strength: 0.1,
  deep_supervision: false,
  deep_supervision_weight: 0.2,
  strength: 1,
  probability: 1,
  window: 'progress',
  start_percent: 0,
  end_percent: 0.4,
  ref_steps: 30,
  shift: 3,
  min_timestep: 819,
  max_timestep: 1000,
  apply_to_samples: false,
};

export function jointFamily(arch?: string) {
  if (arch && ['krea2', 'krea2:turbo', 'krea2:o_edit', 'krea2:o_edit_turbo'].includes(arch)) return 'krea2';
  if (arch && ['moss_image', 'moss_image:base', 'moss_image:edit', 'moss_image:base_edit'].includes(arch))
    return 'moss_image';
  return null;
}

export const trainingLabel = (arch?: string) =>
  jointFamily(arch) === 'krea2' ? 'Krea 2' : jointFamily(arch) === 'moss_image' ? 'MOSS-Image' : 'Anima';

export const animaDepth = (arch?: string) => {
  const family = jointFamily(arch);
  if (family) return family === 'krea2' ? 28 : 42;
  return arch === 'anima' ? 28 : arch === 'anima:2.9b' ? 40 : 0;
};

export const supportsReduction = (arch?: string) => arch === 'anima' || !!jointFamily(arch);
export const extraLoopCalls = (cfg: AnimaLoopConfig) =>
  cfg.enabled && cfg.strength > 0 && cfg.probability > 0 ? (cfg.last_block - cfg.first_block + 1) * (cfg.passes - 1) : 0;

// The probability gate runs before a uniform draw. Depth 1 is an ordinary prediction.
export function loopProfile(cfg: AnimaLoopConfig, modelDepth = 28) {
  const extra = extraLoopCalls(cfg);
  const low = cfg.random_depth ? (cfg.min_passes ?? 1) : cfg.passes;
  const minExtra = extra ? (cfg.last_block - cfg.first_block + 1) * (low - 1) : 0;
  const supervised = extra > 0 && cfg.deep_supervision && (cfg.deep_supervision_weight ?? defaultAnimaLoop.deep_supervision_weight) > 0;
  const exits = (p: number) => supervised ? Math.max(0, Math.min(p, cfg.backprop_passes || p) - 1) : 0;
  const suffix = (depth: number) => Math.max(0, depth - cfg.last_block - 1);
  const calls = (base: number, repeated: number, tail = 0) => {
    const min = base + (extra ? repeated * (low - 1) + tail * exits(low) : 0);
    const max = base + (extra ? repeated * (cfg.passes - 1) + tail * exits(cfg.passes) : 0);
    return min === max ? String(max) : `${min}~${max}`;
  };
  const breakdown = (depth: number) => {
    if (!extra || !Number.isInteger(low) || low < 1 || !Number.isInteger(cfg.passes) || cfg.passes > 8) return [];
    return Array.from({ length: cfg.passes - low + 1 }, (_, i) => {
      const passes = low + i;
      const backward = Math.min(passes, cfg.backprop_passes || passes);
      const blocks = depth + (passes - 1) * (cfg.last_block - cfg.first_block + 1) + exits(passes) * suffix(depth);
      return { passes, forwardOnly: passes - backward, backward, blocks };
    });
  };
  // The exit count saturates at K-1, so average over the actual depth draws.
  const draws = supervised ? breakdown(modelDepth) : [];
  return {
    extra,
    maxExits: exits(cfg.passes),
    maxTailCalls: exits(cfg.passes) * suffix(modelDepth),
    meanExtra: draws.length ? draws.reduce((s, d) => s + d.blocks - modelDepth, 0) / draws.length : (minExtra + extra) / 2,
    repeatShare: !extra ? 0 : low === 1 ? (cfg.passes - 1) / cfg.passes : 1,
    calls,
    breakdown,
    total: (depth: number) => calls(depth, cfg.last_block - cfg.first_block + 1, suffix(depth)),
  };
}

export const stepIndex = (p: number, steps: number) => Math.ceil(p * steps - 1e-7);

function boundary(percent: number, cfg: AnimaLoopConfig) {
  const i = stepIndex(percent, cfg.ref_steps);
  if (i >= cfg.ref_steps) return 0;
  const u = 1 - Math.floor(i * (1000 / cfg.ref_steps)) / 1000;
  return Math.floor((1000 * cfg.shift * u) / (1 + (cfg.shift - 1) * u) + 1e-7);
}

// Integer training timesteps in (sigma_stop, sigma_start], or inclusive custom bounds.
export function loopTimesteps(c: AnimaLoopConfig): [number, number] {
  if (c.window === 'timestep') return [c.min_timestep, c.max_timestep];
  return [boundary(c.end_percent, c) + 1, boundary(c.start_percent, c)];
}

// BaseSDTrainProcess samples flowmatch indices with an exclusive upper limit.
// Exclude nonuniform schedules and account for a forced full-noise first step.
export function loopShare(proc: ProcessConfig, lo: number, hi: number, probability: number): number | null {
  const train = proc.train;
  if (
    (train.content_or_style || 'balanced') !== 'balanced' ||
    !['weighted', 'linear'].includes(train.timestep_type) ||
    train.noise_scheduler !== 'flowmatch' ||
    (train.num_train_timesteps ?? 1000) !== 1000
  )
    return null;
  const first = Math.max(0, train.min_denoising_steps ?? 0);
  const end = Math.min(999, train.max_denoising_steps ?? 999);
  if (end < first) return null;
  const n = Math.max(1, end - first);
  const hits = Math.max(0, Math.min(first + n, 1001 - lo) - Math.max(first, 1000 - hi));
  const forced = Math.min(1, Math.max(0, train.first_timestep_chance ?? 0));
  return (((1 - forced) * hits) / n + (hi >= 1000 && lo <= 1000 ? forced : 0)) * probability;
}

export function animaLoopError(proc?: ProcessConfig): string | null {
  const raw = proc?.train?.anima_loop;
  if (raw == null) return null;
  if (typeof raw !== 'object' || Array.isArray(raw)) return '루프 설정은 객체로 입력하세요.';
  if (raw.enabled === false || raw.enabled === undefined) return null;
  const cfg = { ...defaultAnimaLoop, ...raw };
  const model = proc?.model;
  const depth = animaDepth(model?.arch);
  if (!depth) return '루프 학습은 Anima, Krea 2, MOSS-Image에서 사용할 수 있습니다.';
  if (Object.keys(raw).some(k => !Object.prototype.hasOwnProperty.call(defaultAnimaLoop, k))) {
    return '지원하지 않는 루프 설정 항목이 있습니다. Advanced 설정을 확인하세요.';
  }
  if (cfg.enabled !== true || [cfg.apply_to_samples, cfg.random_depth, cfg.input_injection, cfg.deep_supervision]
    .some(value => typeof value !== 'boolean'))
    return '루프 스위치에는 true 또는 false를 사용하세요.';
  if (!['layer', 'range'].includes(cfg.mode) || !['progress', 'timestep'].includes(cfg.window))
    return '반복 방식과 적용 구간을 확인하세요.';
  const valid = (n: number, lo: number, hi: number) => Number.isFinite(n) && n >= lo && n <= hi;
  const whole = (n: number, lo: number, hi: number) => Number.isInteger(n) && valid(n, lo, hi);
  if (
    !whole(cfg.first_block, 0, depth - 1) ||
    !whole(cfg.last_block, 0, depth - 1) ||
    cfg.first_block > cfg.last_block
  )
    return `블록 번호는 0~${depth - 1} 사이의 정수로, 시작 블록이 끝 블록보다 작거나 같아야 합니다.`;
  if (!whole(cfg.passes, 1, 8)) return '총 통과 횟수는 1~8 사이의 정수로 입력하세요.';
  if (!whole(cfg.min_passes, 1, 8) || (cfg.random_depth && cfg.min_passes > cfg.passes))
    return '최소 통과 횟수는 1~8 사이의 정수로, 무작위 학습 시 최대 통과 횟수 이하여야 합니다.';
  if (!whole(cfg.backprop_passes, 0, cfg.passes))
    return '역전파 횟수는 총 통과 횟수 이하의 정수로 입력하세요. 0이면 모든 통과에 역전파합니다.';
  if (!valid(cfg.strength, 0, 1)) return '반복 강도는 0~1 사이로 입력하세요.';
  if (!valid(cfg.input_injection_strength, 0, 1)) return '입력 재주입 비율은 0~100% 사이로 입력하세요.';
  if (!valid(cfg.deep_supervision_weight, 0, 1) || cfg.deep_supervision_weight === 1)
    return '최종 예측의 비중이 남도록 중간 손실 비중은 0% 이상 100% 미만으로 입력하세요.';
  if (!valid(cfg.probability, 0, 1)) return '학습 적용 확률은 0~100% 사이로 입력하세요.';
  if (!whole(cfg.ref_steps, 1, 1000) || !valid(cfg.shift, 0.01, 100))
    return '기준 스텝은 1~1000, Shift는 0.01~100 사이로 입력하세요.';
  if (!valid(cfg.start_percent, 0, 1) || !valid(cfg.end_percent, 0, 1))
    return '적용 시작과 종료는 0~1 사이로 입력하세요.';
  if (!whole(cfg.min_timestep, 1, 1000) || !whole(cfg.max_timestep, 1, 1000))
    return 'Timestep은 1~1000 사이의 정수로 입력하세요.';
  if (cfg.window === 'timestep' && cfg.min_timestep > cfg.max_timestep)
    return '최소 Timestep이 최대값보다 클 수 없습니다.';
  if (
    cfg.window === 'progress' &&
    stepIndex(cfg.start_percent, cfg.ref_steps) >= stepIndex(cfg.end_percent, cfg.ref_steps)
  )
    return '적용 구간에 기준 샘플링 스텝이 한 개 이상 들어가야 합니다.';
  const [lo, hi] = loopTimesteps(cfg);
  if (lo > hi && ['weighted', 'linear'].includes(proc?.train?.timestep_type || ''))
    return '해당 구간에 정수 Timestep이 없습니다. 구간을 넓혀 주세요.';
  if (model?.compile && !model?.block_compile)
    return '블록 단위 컴파일을 사용하거나 Compile Model을 꺼 주세요.';
  if (model?.layer_offloading && (model.layer_offloading_transformer_percent ?? 1) > 0)
    return '반복 블록을 GPU에 유지하려면 Transformer 레이어 오프로딩을 꺼 주세요.';
  return null;
}
