import type { ProcessConfig } from '@/types';
import { animaDepth } from './animaLoop';

export const decoderLossDefaults = {
  decoder_loss_weight: 0,
  decoder_loss_sigma_max: 0.5,
  decoder_loss_crop_size: 512,
  decoder_loss_crops: 2,
};

export type DecoderLossKey = keyof typeof decoderLossDefaults;
export const decoderLossKeys = Object.keys(decoderLossDefaults) as DecoderLossKey[];

export function decoderLossError(proc?: ProcessConfig): string | null {
  const train = proc?.train;
  if (!train || train.decoder_loss_weight === undefined || train.decoder_loss_weight === 0) return null;
  if (!animaDepth(proc?.model?.arch)) return 'LPL은 Anima, Krea 2, MOSS-Image에서 사용할 수 있습니다.';
  if (String(train.loss_type) === 'mean_flow') return 'MeanFlow 손실과 LPL은 함께 사용할 수 없습니다.';
  const cfg = { ...decoderLossDefaults, ...train };
  if (!Number.isFinite(cfg.decoder_loss_weight) || cfg.decoder_loss_weight <= 0)
    return 'LPL 가중치는 0보다 큰 숫자로 입력하세요. 사용하지 않으면 스위치를 꺼 주세요.';
  if (!Number.isFinite(cfg.decoder_loss_sigma_max) || cfg.decoder_loss_sigma_max <= 0 || cfg.decoder_loss_sigma_max > 1)
    return 'LPL 최대 시그마는 0 초과 1 이하로 입력하세요.';
  if (!Number.isInteger(cfg.decoder_loss_crop_size) || cfg.decoder_loss_crop_size < 128 || cfg.decoder_loss_crop_size % 16)
    return 'LPL 크롭 크기는 128px 이상의 16 배수로 입력하세요.';
  if (!Number.isInteger(cfg.decoder_loss_crops) || cfg.decoder_loss_crops < 1)
    return 'LPL 이미지당 크롭 수는 양의 정수로 입력하세요.';
  return null;
}
