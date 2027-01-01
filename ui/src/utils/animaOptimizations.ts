import type { AnimaOptimizationConfig, ProcessConfig } from '@/types';
import { animaDepth, jointFamily, supportsReduction } from './animaLoop';

export const defaultAnimaOptimizations: AnimaOptimizationConfig = {
  enabled: false,
  attention: 'auto',
  fuse_qkv: true,
  dynamic_sequence: true,
  fast_lokr: true,
  cache_conditioning: false,
  cache_batch_size: 8,
  caption_variants: 4,
  rs_memory: false,
  rs_replay: false,
  rs_reserve_mib: 2048,
  rs_lora: false,
  rs_norm: false,
  fold_mode: 'off',
  fold_dense_tail: 0,
  fold_direct: false,
};

export function animaOptimizationError(proc?: ProcessConfig): string | null {
  const raw = proc?.train?.anima_optimizations;
  if (raw == null) return null;
  if (typeof raw !== 'object' || Array.isArray(raw)) return '학습 가속 설정은 객체로 입력하세요.';
  const cfg = { ...defaultAnimaOptimizations, ...raw };
  if (Object.keys(raw).some(k => !Object.prototype.hasOwnProperty.call(defaultAnimaOptimizations, k)))
    return '학습 가속 설정에 알 수 없는 항목이 있습니다.';
  for (const key of ['enabled', 'fuse_qkv', 'dynamic_sequence', 'fast_lokr', 'cache_conditioning',
                     'rs_memory', 'rs_replay', 'rs_lora', 'rs_norm', 'fold_direct'] as const)
    if (typeof cfg[key] !== 'boolean') return '학습 가속 스위치에는 true 또는 false를 사용하세요.';
  if (!['off', 'fold', 'route'].includes(cfg.fold_mode)) return '이미지 토큰 축소 방식을 확인하세요.';
  if (!Number.isInteger(cfg.fold_dense_tail) || cfg.fold_dense_tail < 0 || cfg.fold_dense_tail > 2147483647)
    return '마지막 전체 토큰 학습 스텝 수는 0~2147483647 사이의 정수로 입력하세요.';
  if (!Number.isInteger(cfg.rs_reserve_mib) || cfg.rs_reserve_mib < 0 || cfg.rs_reserve_mib > 1048576)
    return 'RS 여유 VRAM은 0~1,048,576 MiB 사이의 정수로 입력하세요.';
  if (!['auto', 'native', 'flash', 'cudnn'].includes(cfg.attention)) return 'DiT 어텐션 방식을 확인하세요.';
  if (!Number.isInteger(cfg.caption_variants) || cfg.caption_variants < 1 || cfg.caption_variants > 32)
    return '캡션 변형 수는 1~32 사이의 정수로 입력하세요.';
  if (!Number.isInteger(cfg.cache_batch_size) || cfg.cache_batch_size < 1 || cfg.cache_batch_size > 32)
    return '캡션 캐시 배치 크기는 1~32 사이의 정수로 입력하세요.';
  if (!cfg.enabled || !proc) return null;
  if (!animaDepth(proc.model?.arch)) return '학습 가속은 Anima, Krea 2, MOSS-Image에서 사용할 수 있습니다.';
  if (cfg.fold_mode !== 'off') {
    if (!supportsReduction(proc.model.arch)) return '이미지 토큰 축소는 28블록 Anima Base, Krea 2, MOSS-Image에서 사용할 수 있습니다.';
    if (!proc.network || proc.train.train_unet === false) return '이미지 토큰 축소에는 DiT 어댑터 학습이 필요합니다.';
    if (proc.model.compile && !proc.model.block_compile)
      return '이미지 토큰 축소에는 블록 단위 컴파일을 사용하거나 Compile Model을 꺼 주세요.';
    if (proc.model.layer_offloading && (proc.model.layer_offloading_transformer_percent ?? 1) > 0)
      return '이미지 토큰 축소를 사용하려면 Transformer 레이어 오프로딩을 꺼 주세요.';
    const steps = proc.train.steps ?? 1000;
    if (proc.train.train_duration_unit !== 'epochs' && (!Number.isInteger(steps) || cfg.fold_dense_tail >= steps))
      return '마지막 전체 토큰 학습 스텝 수는 전체 스텝 수보다 작아야 합니다.';
  }
  if (!cfg.cache_conditioning) return null;
  if (!proc.network || proc.train.train_text_encoder || proc.model.model_kwargs?.train_text_conditioner)
    return jointFamily(proc.model.arch)
      ? '텍스트 캐시는 텍스트 인코더를 고정한 어댑터 학습에서만 사용할 수 있습니다.'
      : '최종 조건 캐시는 Qwen과 LLM Adapter를 고정한 어댑터 학습에서만 사용할 수 있습니다.';
  if (proc.train.short_and_long_captions || proc.train.short_and_long_captions_encoder_split)
    return jointFamily(proc.model.arch)
      ? '이중 캡션을 사용하려면 텍스트 인코더 출력 캐시를 끄세요.'
      : '이중 캡션을 사용하려면 최종 조건 캐시를 끄세요.';
  return null;
}
