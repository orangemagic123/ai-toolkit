'use client';

import { useRef } from 'react';
import Card from '@/components/Card';
import { NumberInput } from '@/components/formInputs';
import type { ProcessConfig } from '@/types';
import { animaDepth, jointFamily, trainingLabel, defaultAnimaLoop, loopTimesteps } from '@/utils/animaLoop';
import { decoderLossDefaults, decoderLossError, decoderLossKeys, type DecoderLossKey } from '@/utils/decoderLoss';

type Props = {
  processConfig: ProcessConfig;
  onChange: (key: DecoderLossKey, value: number) => void;
};

export default function DecoderLoss({ processConfig: proc, onChange }: Props) {
  const lastWeight = useRef(1);
  const arch = proc.model?.arch;
  if (!animaDepth(arch)) return null;
  const cfg = { ...decoderLossDefaults, ...proc.train };
  const enabled = cfg.decoder_loss_weight !== 0;
  const error = decoderLossError(proc);
  const masked = proc.datasets?.filter(d => d.caption_format === 'moss_json' && d.mask_watermarks).length ?? 0;
  const loop = { ...defaultAnimaLoop, ...cfg.anima_loop };
  const threshold = Number((1000 * cfg.decoder_loss_sigma_max).toFixed(6));
  const separate = loop.enabled && loopTimesteps(loop)[0] > threshold;
  const toggle = (on: boolean) => {
    if (on) {
      // Export all four values to Advanced/YAML even when only the switch was used.
      for (const key of decoderLossKeys) {
        if (key !== 'decoder_loss_weight' && proc.train[key] === undefined) onChange(key, decoderLossDefaults[key]);
      }
    } else if (Number.isFinite(cfg.decoder_loss_weight) && cfg.decoder_loss_weight > 0) {
      lastWeight.current = cfg.decoder_loss_weight;
    }
    onChange('decoder_loss_weight', on ? lastWeight.current : 0);
  };
  return (
    <Card title={`${trainingLabel(arch)} · LPL 잠재 지각 손실`} toggled={enabled} onToggle={toggle}>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <NumberInput
          label="LPL 가중치" value={cfg.decoder_loss_weight} required min={0.0001}
          onChange={v => {
            // Keep the panel open while typing the leading zero of e.g. 0.5.
            if (v != null && v !== 0) onChange('decoder_loss_weight', v);
          }}
        />
        <NumberInput label="최대 시그마 (σ)" value={cfg.decoder_loss_sigma_max} required min={0} max={1}
          onChange={v => v != null && onChange('decoder_loss_sigma_max', v)} />
        <NumberInput label="크롭 크기 (px, 16의 배수)" value={cfg.decoder_loss_crop_size} required min={128}
          onChange={v => v != null && onChange('decoder_loss_crop_size', v)} />
        <NumberInput label="이미지당 크롭 수" value={cfg.decoder_loss_crops} required min={1}
          onChange={v => v != null && onChange('decoder_loss_crops', v)} />
      </div>
      {error ? (
        <p role="alert" className="text-sm text-red-400">{error}</p>
      ) : (
        <div className="space-y-1 py-1 text-xs leading-relaxed text-gray-400">
          <p>
            0 &lt; Timestep ≤ {threshold} 구간에서 최종 예측과 원본의 VAE 디코더 특징을 비교합니다.
            가중치 1은 anima_lora의 기본 배율입니다. 크롭이 클수록 VRAM을 더 쓰고, 개수가 많을수록 학습 시간이 늘어납니다.
          </p>
          <p>
            {jointFamily(arch) === 'moss_image'
              ? 'MOSS-Image는 FLUX.2 디코더와 원본 크롭의 채널별 통계를 사용합니다.'
              : 'Qwen-Image 디코더와 anima_lora의 채널별 보정값을 사용합니다.'}
            {' '}현재 VAE와 같은 VAE로 만든 잠재값 캐시를 사용하세요.
          </p>
          <p>
            {masked > 0
              ? `데이터셋 ${masked}개에서 Auto Mask Watermarks가 켜져 있습니다. JSON의 워터마크 영역을 LPL에서도 제외합니다.`
              : '워터마크를 제외하려면 각 데이터셋에서 MOSS JSON과 Auto Mask Watermarks를 켜세요.'}
          </p>
          {separate && <p>현재 루프 구간과 LPL 구간은 겹치지 않습니다. 각 이미지의 Timestep에 따라 따로 적용됩니다.</p>}
          {cfg.anima_optimizations?.enabled && cfg.anima_optimizations.rs_memory && (
            <p>RS는 설정한 여유 VRAM에 LPL 계산용 예상 메모리를 더해 블록 재계산 횟수를 조절합니다.</p>
          )}
        </div>
      )}
    </Card>
  );
}
