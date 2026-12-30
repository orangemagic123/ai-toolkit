'use client';

import Card from '@/components/Card';
import type { AnimaLoopConfig, ProcessConfig } from '@/types';
import {
  animaDepth,
  animaLoopError,
  defaultAnimaLoop,
  loopShare,
  loopTimesteps,
  stepIndex,
} from '@/utils/animaLoop';

const inputClass =
  'block mt-1 h-9 w-full min-w-0 rounded border border-gray-700 bg-gray-950 px-2 text-sm text-gray-100 focus:border-blue-500 focus:ring-1 focus:ring-blue-500';
const labelClass = 'block min-w-0 text-xs text-gray-300';

function Numeric({
  label,
  value,
  set,
  min,
  max,
  step = 1,
}: {
  label: string;
  value: number;
  set: (n: number) => void;
  min: number;
  max: number;
  step?: number;
}) {
  return (
    <label className={labelClass}>
      {label}
      <input
        type="number"
        className={inputClass}
        value={Number.isFinite(value) ? value : ''}
        required
        min={min}
        max={max}
        step={step === 1 || Math.abs(value / step - Math.round(value / step)) < 1e-8 ? step : 'any'}
        onChange={e => set(e.currentTarget.valueAsNumber)}
      />
    </label>
  );
}

type Props = {
  processConfig: ProcessConfig;
  onChange: (value: AnimaLoopConfig) => void;
};

export default function AnimaLoop({ processConfig: proc, onChange }: Props) {
  const depth = animaDepth(proc.model?.arch);
  if (!depth) return null;
  const cfg = { ...defaultAnimaLoop, ...proc.train.anima_loop };
  const update = (patch: Partial<AnimaLoopConfig>) => onChange({ ...cfg, ...patch });
  const error = animaLoopError(proc);
  const [lo, hi] = loopTimesteps(cfg);
  const custom = cfg.window === 'timestep';
  const blockCount = cfg.last_block - cfg.first_block + 1;
  const extra = blockCount * (cfg.passes - 1);
  const inactive = cfg.passes === 1 || cfg.strength === 0 || cfg.probability === 0;
  const amount = loopShare(proc, lo, hi, cfg.probability);
  const stepFrom = stepIndex(cfg.start_percent, cfg.ref_steps);
  const stepTo = stepIndex(cfg.end_percent, cfg.ref_steps);
  const isC =
    !custom &&
    cfg.mode === 'layer' &&
    cfg.first_block === 10 &&
    cfg.last_block === 17 &&
    cfg.passes === 2 &&
    cfg.strength === 1 &&
    cfg.start_percent === 0 &&
    cfg.end_percent === 0.4 &&
    cfg.ref_steps === 30 &&
    cfg.shift === 3;
  const toggle = (enabled: boolean) => update({ enabled });
  const preset = (p: number) =>
    onChange({ ...defaultAnimaLoop, enabled: true, probability: p, apply_to_samples: cfg.apply_to_samples });
  const percent = Math.round(cfg.probability * 1000000) / 10000;

  return (
    <Card title="Anima Loop Training · 루프 학습" toggled={cfg.enabled === true} onToggle={toggle}>
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-gray-800 pb-3">
        <div className="flex flex-wrap items-center gap-2">
          {([1, 0.5] as const).map(p => {
            const selected = isC && cfg.probability === p;
            return (
              <button
                type="button"
                key={p}
                aria-pressed={selected}
                onClick={() => preset(p)}
                className={`rounded-md border px-3 py-1.5 text-xs font-semibold ${
                  selected
                    ? 'border-blue-500 bg-blue-500/15 text-blue-300'
                    : 'border-gray-700 text-gray-300 hover:border-gray-500'
                }`}
              >
                {p === 1 ? 'C · 100%' : 'C 혼합 · 50%'}
              </button>
            );
          })}
          {(!isC || ![1, 0.5].includes(cfg.probability)) && (
            <span className="text-xs text-gray-400">직접 설정</span>
          )}
        </div>
        <p className="text-xs text-gray-400">같은 가중치를 반복 사용하고 최종 예측으로 손실을 계산합니다.</p>
      </div>
      <div className="grid grid-cols-1 gap-x-6 gap-y-4 break-keep pb-2 pt-1 md:grid-cols-2 xl:grid-cols-4">
        <div className="min-w-0 space-y-3">
          <label className={labelClass}>
            반복 방식
            <select
              className={inputClass}
              value={cfg.mode}
              onChange={e => update({ mode: e.target.value as AnimaLoopConfig['mode'] })}
            >
              <option value="layer">Layer · 블록별</option>
              <option value="range">Range · 구간 전체</option>
            </select>
          </label>
          <div className="grid grid-cols-2 gap-3">
            <Numeric
              label="시작 블록"
              value={cfg.first_block}
              set={first_block => update({ first_block })}
              min={0}
              max={depth - 1}
            />
            <Numeric
              label="끝 블록"
              value={cfg.last_block}
              set={last_block => update({ last_block })}
              min={0}
              max={depth - 1}
            />
          </div>
          <p className="text-xs leading-5 text-gray-400">
            0~{depth - 1}번 중 양 끝을 포함합니다.{' '}
            {cfg.mode === 'layer'
              ? '블록마다 반복하고, 매번 잔차를 총 통과 횟수로 나눕니다.'
              : '선택한 구간 전체를 순서대로 다시 통과합니다.'}
          </p>
        </div>
        <div className="min-w-0 space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <Numeric
              label="총 통과 횟수"
              value={cfg.passes}
              set={passes => update({ passes })}
              min={1}
              max={8}
            />
            <Numeric
              label="반복 강도"
              value={cfg.strength}
              set={strength => update({ strength })}
              min={0}
              max={1}
              step={0.05}
            />
          </div>
          <Numeric
            label="학습 적용 확률 (%)"
            value={percent}
            set={n => update({ probability: n / 100 })}
            min={0}
            max={100}
            step={0.1}
          />
          <p className="text-xs leading-5 text-gray-400">
            첫 통과를 포함해 횟수를 셉니다. 적용 확률은 지정한 구간 안에서만 사용합니다.
          </p>
        </div>
        <div className="min-w-0 space-y-3">
          <label className={labelClass}>
            적용 구간 기준
            <select
              className={inputClass}
              value={cfg.window}
              onChange={e => {
                if (e.target.value === 'timestep') {
                  const bounds = !error && lo <= hi ? { min_timestep: lo, max_timestep: hi } : {};
                  update({ window: 'timestep', ...bounds });
                } else {
                  update({ window: 'progress' });
                }
              }}
            >
              <option value="progress">추론 진행률 · Simple</option>
              <option value="timestep">학습 Timestep 직접 지정</option>
            </select>
          </label>
          {custom ? (
            <>
              <div className="grid grid-cols-2 gap-3">
                <Numeric
                  label="최소 Timestep"
                  value={cfg.min_timestep}
                  set={min_timestep => update({ min_timestep })}
                  min={1}
                  max={1000}
                />
                <Numeric
                  label="최대 Timestep"
                  value={cfg.max_timestep}
                  set={max_timestep => update({ max_timestep })}
                  min={1}
                  max={1000}
                />
              </div>
              <p className="text-xs leading-5 text-gray-400">
                양 끝을 포함합니다. 1000에 가까울수록 노이즈가 많습니다.
              </p>
            </>
          ) : (
            <>
              <div className="grid grid-cols-2 gap-3">
                <Numeric
                  label="적용 시작 (0~1)"
                  value={cfg.start_percent}
                  set={start_percent => update({ start_percent })}
                  min={0}
                  max={1}
                  step={0.01}
                />
                <Numeric
                  label="적용 종료 (0~1)"
                  value={cfg.end_percent}
                  set={end_percent => update({ end_percent })}
                  min={0}
                  max={1}
                  step={0.01}
                />
                <Numeric
                  label="기준 스텝"
                  value={cfg.ref_steps}
                  set={ref_steps => update({ ref_steps })}
                  min={1}
                  max={1000}
                />
                <Numeric
                  label="기준 Shift"
                  value={cfg.shift}
                  set={shift => update({ shift })}
                  min={0.01}
                  max={100}
                  step={0.1}
                />
              </div>
              <p className="text-xs leading-5 text-gray-400">
                ComfyUI의 Simple 일정에서 구간을 환산합니다. 종료 지점은 제외합니다.
              </p>
            </>
          )}
        </div>
        <div className="min-w-0 space-y-3">
          {error ? (
            <div
              role="alert"
              className="rounded-md border border-red-700/60 bg-red-950/40 p-3 text-sm text-red-300"
            >
              {error}
            </div>
          ) : (
            <div
              className="space-y-2 rounded-md border border-gray-700 bg-gray-950 px-3 py-3 text-xs text-gray-300"
              aria-live="polite"
            >
              <div className="flex justify-between gap-3">
                <span className="font-semibold text-gray-200">학습 Timestep</span>
                <span className="font-semibold tabular-nums text-blue-300">
                  {lo <= hi ? `${lo}~${hi}` : '연속값 구간'}
                </span>
              </div>
              <div className="relative h-1.5 overflow-hidden rounded bg-gray-700">
                <div
                  className="absolute h-full rounded bg-blue-400"
                  style={{ left: `${(1000 - hi) / 10}%`, width: `${Math.max(0.1, (hi - lo + 1) / 10)}%` }}
                />
              </div>
              <div className="flex justify-between text-gray-400">
                <span>고노이즈</span>
                <span>저노이즈</span>
              </div>
              {!custom && (
                <p>
                  추론 기준 {stepFrom + 1}~{stepTo} / {cfg.ref_steps}스텝
                </p>
              )}
              {inactive ? (
                <p className="text-amber-300">현재 값에서는 학습 루프를 건너뜁니다.</p>
              ) : (
                <>
                  <p>
                    적용 시 블록 호출 {depth} → {depth + extra}회
                  </p>
                  {amount !== null && (
                    <p>
                      전체 적용 예상 약 {(amount * 100).toFixed(1)}%<br />
                      단일 배치 기준 평균 블록 호출 +{(((amount * extra) / depth) * 100).toFixed(1)}%
                    </p>
                  )}
                </>
              )}
            </div>
          )}
          <label className="flex cursor-pointer items-start gap-2 text-sm text-gray-200">
            <input
              type="checkbox"
              className="mt-1 accent-blue-500"
              checked={!!cfg.apply_to_samples}
              onChange={e => update({ apply_to_samples: e.target.checked })}
            />
            학습 중 샘플에도 루프 적용
          </label>
          <p className="text-xs leading-5 text-gray-400">
            {cfg.apply_to_samples && proc.train.disable_sampling ? (
              <span className="text-amber-300">
                샘플 생성이 꺼져 있습니다. 샘플을 생성하려면 Sampling도 켜세요.
              </span>
            ) : cfg.apply_to_samples ? (
              '샘플에는 적용 확률과 무관하게 같은 Timestep 구간을 사용합니다.'
            ) : (
              '샘플은 일반 추론으로 생성합니다.'
            )}{' '}
            ComfyUI에서는 루프 노드를 따로 설정하세요.
          </p>
        </div>
      </div>
    </Card>
  );
}
