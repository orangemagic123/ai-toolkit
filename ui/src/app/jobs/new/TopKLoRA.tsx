'use client';

import Card from '@/components/Card';
import type { ProcessConfig, TopKLoRAConfig } from '@/types';
import { defaultTopK, resolveTopK, topkError, topkStop, targetsFor } from '@/utils/topkLora';
import { jointFamily } from '@/utils/animaLoop';

const box =
  'mt-1 block h-9 w-full min-w-0 rounded border border-gray-700 bg-gray-950 px-2 text-sm text-gray-100 focus:border-blue-500 focus:ring-1 focus:ring-blue-500';
const labelClass = 'block min-w-0 text-xs text-gray-300';
const hint = 'text-xs leading-5 text-gray-400';

function Numeric({
  label,
  value,
  set,
  min,
  max,
  decimal = false,
  placeholder,
}: {
  label: string;
  value: number | null | undefined;
  set: (v: number) => void;
  min: number;
  max: number;
  decimal?: boolean;
  placeholder?: string;
}) {
  return (
    <label className={labelClass}>
      {label}
      <input
        className={box}
        type="number"
        min={min}
        max={max}
        step={decimal ? 'any' : 1}
        placeholder={placeholder}
        required={!placeholder}
        value={value != null && Number.isFinite(value) ? value : ''}
        onChange={e => set(e.currentTarget.valueAsNumber)}
      />
    </label>
  );
}

type Props = { processConfig: ProcessConfig; onChange: (value: TopKLoRAConfig) => void };

export default function TopKLoRA({ processConfig: proc, onChange }: Props) {
  const cfg = resolveTopK(proc.network);
  if (!cfg) return null;
  const update = (patch: Partial<TopKLoRAConfig>) => onChange({ ...cfg, ...patch });
  const issue = topkError(proc);
  const hybrid = proc.network?.type === 'lokr';
  const family = jointFamily(proc.model.arch);
  const topkTargets = targetsFor(proc.model.arch);
  const epochs = proc.train.train_duration_unit === 'epochs';
  const duration = Math.round(cfg.anneal_fraction * 1000000) / 10000;
  const stop = topkStop(cfg, epochs ? 1000000 : proc.train.steps);
  const initial = stop ? cfg.k_start : cfg.k;
  const active = ((100 * cfg.k) / cfg.rank).toFixed(1);
  const share = stop ? (epochs ? cfg.anneal_fraction : stop / proc.train.steps) : 0;
  const w = proc.network?.network_kwargs;
  const estimate =
    (proc.model.arch === 'anima' || !!family) &&
    (cfg.target === 'cross_v' || cfg.target === 'cross_kv') &&
    !w?.ignore_if_contains?.length &&
    !(w && typeof w === 'object' && 'only_if_contains' in w);
  const kv = cfg.target === 'cross_kv';
  // MOSS shares one down projection. Only the trainable output rows are stored.
  const count = family === 'moss_image' ? 42 : kv ? 56 : 28;
  const width = family === 'moss_image' ? (kv ? 3 : 2) * 3072 : family === 'krea2' ? 6144 + 1536 : 1024 + 2048;
  const sizeMiB = (count * width * cfg.rank * 2) / (1024 * 1024);
  const preset = (fixed: boolean) =>
    onChange({ ...defaultTopK, ...(fixed ? { k_start: 16, anneal_fraction: 0 } : {}) });
  const calc = (x: number) => {
    const k = x >= share ? cfg.k : initial - Math.round(((initial - cfg.k) * x) / share);
    return 40 - (k / Math.max(1, initial)) * 34;
  };
  const points = issue ? '' : Array.from({ length: 201 }, (_, i) => i + ',' + calc(i / 200)).join(' ');

  return (
    <Card title="TopKLoRA · 토큰별 특징 선택">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-gray-800 pb-3">
        <div className="flex flex-wrap items-center gap-2">
          {([false, true] as const).map(fixed => {
            const selected =
              !issue &&
              cfg.target === 'cross_v' &&
              cfg.rank === 128 &&
              (cfg.alpha == null || cfg.alpha === 128) &&
              cfg.k === 16 &&
              cfg.activation === 'relu' &&
              cfg.gradient === 'ste' &&
              cfg.temperature === 1 &&
              (fixed ? initial === 16 : cfg.k_start === 64 && cfg.anneal_fraction === 0.1);
            return (
              <button
                type="button"
                key={String(fixed)}
                aria-pressed={selected}
                onClick={() => preset(fixed)}
                className={
                  'rounded-md border px-3 py-1.5 text-xs font-semibold ' +
                  (selected
                    ? 'border-blue-500 bg-blue-500/15 text-blue-300'
                    : 'border-gray-700 text-gray-300 hover:border-gray-500')
                }
              >
                {fixed ? 'V · 고정 K 16' : 'V · K 64 → 16'}
              </button>
            );
          })}
        </div>
        <div className={hint}>
          {hybrid
            ? '선택한 레이어는 TopKLoRA, 나머지 학습 대상은 LoKr' +
              (proc.network?.use_dora ? ' + DoRA' : '') +
              '를 사용합니다.'
            : '선택한 레이어에만 TopKLoRA를 적용합니다. 다른 레이어의 가중치는 고정됩니다.'}
          {family && <p>텍스트와 이미지가 같은 어텐션을 사용하므로 선택한 투영이 두 종류의 토큰에 모두 적용됩니다.</p>}
          {family === 'moss_image' && (cfg.target === 'cross_v' || cfg.target === 'cross_kv') && (
            <p>통합 QKV에서 {kv ? 'K와 V' : 'V'} 행만 학습합니다. 나머지 행은 혼합형에서도 고정됩니다.</p>
          )}
        </div>
      </div>
      <div className="grid grid-cols-1 gap-x-6 gap-y-4 break-keep pb-2 pt-1 md:grid-cols-2 xl:grid-cols-4">
        <div className="min-w-0 space-y-3">
          <label className={labelClass}>
            적용 레이어
            <select
              value={cfg.target}
              className={box}
              onChange={e => update({ target: e.currentTarget.value as TopKLoRAConfig['target'] })}
            >
              {Object.entries(topkTargets)
                .filter(([v]) => !hybrid || v !== 'all_linear' || cfg.target === v)
                .map(([v, l]) => (
                  <option key={v} value={v}>
                    {l}
                  </option>
                ))}
            </select>
          </label>
          <div className="grid grid-cols-2 gap-3">
            <Numeric label="Rank" min={1} max={8192} value={cfg.rank} set={rank => update({ rank })} />
            <Numeric
              label="Alpha"
              min={0.000001}
              max={1000000}
              decimal
              value={cfg.alpha}
              placeholder={'자동 · ' + cfg.rank}
              set={n => update({ alpha: Number.isNaN(n) ? null : n })}
            />
          </div>
          <p className={hint}>
            Rank는 특징 후보 수입니다. Alpha를 비우면 Rank와 같아집니다. Target에서 제외한 레이어는
            건너뜁니다.
          </p>
        </div>
        <div className="min-w-0 space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <Numeric
              label="초기 K"
              min={1}
              max={cfg.rank}
              value={cfg.k_start}
              set={k_start => update({ k_start })}
            />
            <Numeric label="최종 K" min={1} max={cfg.rank} value={cfg.k} set={k => update({ k })} />
          </div>
          <Numeric
            label="K 감소 구간 (%)"
            value={duration}
            set={n => update({ anneal_fraction: n / 100 })}
            min={0}
            max={100}
            decimal
          />
          <p className={hint}>
            전체 학습 초반에 K를 선형으로 줄이고 이후에는 최종 K를 유지합니다. 0%면 처음부터 최종 K를 씁니다.
          </p>
        </div>
        <div className="min-w-0 space-y-3">
          <label className={labelClass}>
            활성화 함수
            <select
              className={box}
              value={cfg.activation}
              onChange={e => update({ activation: e.currentTarget.value as TopKLoRAConfig['activation'] })}
            >
              <option value="relu">ReLU → Top-K</option>
              <option value="linear">Linear → Top-K</option>
            </select>
          </label>
          <div className="grid grid-cols-2 gap-3">
            <label className={labelClass}>
              역전파
              <select
                className={box}
                value={cfg.gradient}
                onChange={e => update({ gradient: e.currentTarget.value as TopKLoRAConfig['gradient'] })}
              >
                <option value="ste">STE</option>
                <option value="hard">Hard</option>
              </select>
            </label>
            {cfg.gradient === 'ste' && (
              <Numeric
                label="STE 온도"
                value={cfg.temperature}
                min={0.001}
                max={100}
                decimal
                set={temperature => update({ temperature })}
              />
            )}
          </div>
          <p className={hint}>
            {cfg.gradient === 'ste'
              ? 'STE는 선택되지 않은 특징에도 학습 신호를 전달할 수 있습니다.'
              : 'Hard는 선택된 특징만 통해 역전파합니다.'}{' '}
            추론에는 항상 상위 K개만 씁니다.
          </p>
        </div>
        <div className="min-w-0 space-y-3">
          {issue ? (
            <div
              className="rounded-md border border-red-700/60 bg-red-950/40 p-3 text-sm text-red-300"
              role="alert"
            >
              {issue}
            </div>
          ) : (
            <div
              className="space-y-2 rounded-md border border-gray-700 bg-gray-950 p-3 text-xs text-gray-300"
              aria-live="polite"
            >
              <div className="flex justify-between gap-2 font-semibold">
                <span>학습 중 K</span>
                <span className="tabular-nums text-blue-300">
                  {stop ? initial + ' → ' + cfg.k : cfg.k + ' 고정'}
                </span>
              </div>
              <svg
                viewBox="0 0 200 44"
                className="h-12 w-full"
                preserveAspectRatio="none"
                aria-label="K 변화 그래프"
                role="img"
              >
                <line x1="0" y1="40" x2="200" y2="40" stroke="#374151" />
                {stop > 0 && (
                  <line
                    x1={share * 200}
                    y1="0"
                    x2={share * 200}
                    y2="40"
                    stroke="#64748b"
                    strokeDasharray="3 3"
                  />
                )}
                <polyline
                  points={points}
                  fill="none"
                  stroke="#60a5fa"
                  strokeWidth="2"
                  vectorEffect="non-scaling-stroke"
                />
              </svg>
              {stop > 0 && (
                <p>
                  {epochs
                    ? '처음 ' + duration + '% 동안 감소'
                    : stop.toLocaleString('ko-KR') + '스텝 후 감소 종료'}
                </p>
              )}
              <p>최종 활성 비율 최대 {active}%</p>
              {estimate && <p>TopKLoRA만 약 {sizeMiB.toFixed(1)} MiB · BF16</p>}
            </div>
          )}
          <p className="text-xs leading-5 text-amber-200/90">
            ai-toolkit Generate에서 Merge into weights를 끄면 Hook 모드로 작동합니다. ComfyUI 기본 로더는
            지원하지 않습니다.
          </p>
        </div>
      </div>
    </Card>
  );
}
