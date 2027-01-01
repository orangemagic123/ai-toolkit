import type { NetworkConfig, ProcessConfig, TopKLoRAConfig } from '@/types';
import { animaDepth, jointFamily } from '@/utils/animaLoop';

export const defaultTopK: TopKLoRAConfig = {
  target: 'cross_v',
  rank: 128,
  alpha: null,
  k_start: 64,
  k: 16,
  anneal_fraction: 0.1,
  activation: 'relu',
  gradient: 'ste',
  temperature: 1,
};
export const topkTargets = {
  cross_v: 'Cross-Attention · V',
  cross_kv: 'Cross-Attention · K + V',
  cross_attention: 'Cross-Attention 전체',
  attention: 'Self + Cross-Attention',
  attn_mlp: 'Attention + MLP',
  all_linear: '모든 학습 대상 Linear',
};

export function targetsFor(arch?: string) {
  if (!jointFamily(arch)) return topkTargets;
  return {
    ...topkTargets,
    cross_v: 'Joint Attention · V',
    cross_kv: 'Joint Attention · K + V',
    cross_attention: 'Joint Attention · Q + K + V',
    attention: 'Joint Attention 전체',
    attn_mlp: 'Joint Attention + MLP',
  };
}

export function resolveTopK(net?: NetworkConfig): TopKLoRAConfig | null {
  if (!net || (net.type !== 'topklora' && net.topk_lora == null)) return null;
  const raw = net.topk_lora ?? {};
  const rank = raw.rank ?? 128;
  const k = raw.k ?? Math.min(rank, 16);
  const start = raw.k_start ?? (raw.k != null ? k : Math.min(rank, 64));
  return { ...defaultTopK, rank, k, k_start: start, ...raw };
}

export function topkTargetChange(net: NetworkConfig, value: string): NetworkConfig {
  const hybrid = value === 'topk_hybrid';
  const pure = value === 'topklora';
  const type = hybrid ? 'lokr' : value;
  const next = { ...net, type };
  if (type !== 'lora') next.nora = 'off';
  if (pure || hybrid) {
    next.topk_lora = resolveTopK(net) ?? { ...defaultTopK };
    if (hybrid && next.topk_lora.target === 'all_linear')
      next.topk_lora = { ...next.topk_lora, target: 'cross_v' };
    if (hybrid && net.type !== 'lokr') {
      next.use_dora = true;
      if (!(net.lokr_factor > 0)) next.lokr_factor = 4;
    }
    if (pure) next.use_dora = false;
  } else {
    delete next.topk_lora;
  }
  return next;
}

export function topkError(proc?: ProcessConfig): string | null {
  const net = proc?.network;
  if (!net) return null;
  if (net.network_kwargs && typeof net.network_kwargs === 'object' && 'topk_lora' in net.network_kwargs)
    return 'topk_lora는 network 바로 아래에 넣으세요.';
  const raw = net.topk_lora;
  if (raw != null && (typeof raw !== 'object' || Array.isArray(raw))) return 'topk_lora는 객체로 입력하세요.';
  const cfg = resolveTopK(net);
  if (!cfg) return null;
  if (!animaDepth(proc?.model?.arch)) return 'TopKLoRA는 Anima, Anima-2.9B, Krea 2, MOSS-Image에서 사용할 수 있습니다.';
  if (net.type !== 'topklora' && net.type !== 'lokr')
    return 'Target Type에서 TopKLoRA 단독 또는 LoKr 혼합을 선택하세요.';
  if (
    net.network_kwargs != null &&
    (typeof net.network_kwargs !== 'object' || Array.isArray(net.network_kwargs))
  )
    return 'network_kwargs는 객체로 입력하세요.';
  if (net.type === 'topklora' && net.use_dora) return 'DoRA는 혼합 모드의 LoKr에만 적용됩니다.';
  if (net.type === 'lokr' && cfg.target === 'all_linear')
    return '모든 Linear에 적용하려면 TopKLoRA 단독을 선택하세요.';
  if (net.nora && net.nora !== 'off') return 'TopKLoRA를 사용할 때는 NoRA를 꺼 주세요.';
  if (net.all_layers || net.network_kwargs?.full_if_contains?.length)
    return 'TopKLoRA에서 전체 가중치 학습 설정을 해제하세요.';
  if (proc?.train?.merge_network_on_save)
    return 'TopKLoRA는 병합할 수 없습니다. merge_network_on_save를 꺼 주세요.';
  if (proc?.train?.train_unet === false || proc?.train?.train_text_encoder)
    return '디퓨전 모델 학습을 켜고 텍스트 인코더 학습을 꺼 주세요.';
  if (Object.keys(raw ?? {}).some(k => !Object.prototype.hasOwnProperty.call(defaultTopK, k)))
    return '지원하지 않는 TopKLoRA 항목이 있습니다. Advanced 설정을 확인하세요.';
  if (
    typeof cfg.target !== 'string' ||
    !Object.prototype.hasOwnProperty.call(topkTargets, cfg.target) ||
    !['relu', 'linear'].includes(cfg.activation) ||
    !['ste', 'hard'].includes(cfg.gradient)
  )
    return 'TopKLoRA 적용 레이어, 활성화 함수, 역전파 방식을 확인하세요.';
  if (!Number.isInteger(cfg.rank) || cfg.rank < 1 || cfg.rank > 8192)
    return 'Rank는 1~8192 사이의 정수로 입력하세요.';
  if (
    ![cfg.k, cfg.k_start].every(Number.isInteger) ||
    cfg.k < 1 ||
    cfg.k_start < cfg.k ||
    cfg.k_start > cfg.rank
  )
    return '1 ≤ 최종 K ≤ 초기 K ≤ Rank를 만족하는 정수를 입력하세요.';
  const valid = (v: number, a: number, b: number) => Number.isFinite(v) && v >= a && v <= b;
  if (cfg.alpha != null && !valid(cfg.alpha, 0.000001, 1000000))
    return 'Alpha를 비우거나 0.000001~1000000으로 입력하세요.';
  if (!valid(cfg.anneal_fraction, 0, 1)) return 'K 감소 구간은 0~100% 사이로 입력하세요.';
  if (!valid(cfg.temperature, 0.001, 100)) return 'STE 온도는 0.001~100 사이로 입력하세요.';
  const excluded = net.network_kwargs?.exclude_layer_groups ?? [];
  if (!Array.isArray(excluded)) return 'exclude_layer_groups에는 레이어 그룹 목록을 입력하세요.';
  const joint = !!jointFamily(proc?.model?.arch);
  if (joint && net.type === 'lokr' && (net.transformer_only ?? true) &&
      (cfg.target === 'attn_mlp' || (cfg.target === 'attention' && excluded.includes('mlp'))))
    return 'Transformer Only에서 LoKr가 적용될 레이어가 남지 않습니다. TopKLoRA 대상을 줄이거나 단독 모드를 선택하세요.';
  const noAttn = excluded.includes('self_attn') && (joint || excluded.includes('cross_attn'));
  if (
    (cfg.target.startsWith('cross_') && excluded.includes(joint ? 'self_attn' : 'cross_attn')) ||
    (cfg.target === 'attention' && noAttn) ||
    (cfg.target === 'attn_mlp' && noAttn && excluded.includes('mlp'))
  )
    return 'Target의 Exclude Layers에서 TopKLoRA 대상 레이어를 모두 제외했습니다.';
  return null;
}

// Mirrors the Python scheduler. Epoch jobs resolve their actual step count in the loader.
export const topkStop = (cfg: TopKLoRAConfig, steps: number) =>
  cfg.k_start === cfg.k || !cfg.anneal_fraction || steps <= 1
    ? 0
    : Math.min(steps - 1, Math.max(1, Math.ceil(steps * cfg.anneal_fraction)));
