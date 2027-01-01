'use client';

import Card from '@/components/Card';
import type { AnimaLoopConfig, ProcessConfig } from '@/types';
import {
  animaDepth,
  jointFamily,
  trainingLabel,
  animaLoopError,
  defaultAnimaLoop,
  loopProfile,
  loopShare,
  loopTimesteps,
  stepIndex,
} from '@/utils/animaLoop';

const inputClass =
  'block mt-1 h-9 w-full min-w-0 rounded border border-gray-700 bg-gray-950 px-2 text-sm text-gray-100 focus:border-blue-500 focus:ring-1 focus:ring-blue-500';
const labelClass = 'block min-w-0 text-xs text-gray-300';

function Numeric({
  label,
  name,
  value,
  set,
  min,
  max,
  step = 1,
}: {
  label: string;
  name?: string;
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
        name={name}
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
  const joint = jointFamily(proc.model?.arch);
  if (!depth) return null;
  const cfg = { ...defaultAnimaLoop, ...proc.train.anima_loop };
  const update = (patch: Partial<AnimaLoopConfig>) => onChange({ ...cfg, ...patch });
  const error = animaLoopError(proc);
  const [lo, hi] = loopTimesteps(cfg);
  const custom = cfg.window === 'timestep';
  const profile = loopProfile(cfg, depth);
  const inactive = profile.extra === 0;
  const truncated = cfg.backprop_passes !== 0;
  const injecting = cfg.input_injection && cfg.input_injection_strength > 0;
  const paths = !error && (cfg.random_depth || truncated || profile.maxExits > 0) ? profile.breakdown(depth) : [];
  const amount = loopShare(proc, lo, hi, cfg.probability);
  const stepFrom = stepIndex(cfg.start_percent, cfg.ref_steps);
  const stepTo = stepIndex(cfg.end_percent, cfg.ref_steps);
  const isC =
    !custom &&
    cfg.mode === 'layer' &&
    cfg.first_block === 10 &&
    cfg.last_block === 17 &&
    cfg.passes === 2 &&
    !cfg.random_depth &&
    !truncated &&
    !cfg.input_injection &&
    !cfg.deep_supervision &&
    cfg.strength === 1 &&
    cfg.start_percent === 0 &&
    cfg.end_percent === 0.4 &&
    cfg.ref_steps === 30 &&
    cfg.shift === 3;
  const toggle = (enabled: boolean) => update({ enabled });
  const preset = (p: number) =>
    onChange({ ...defaultAnimaLoop, enabled: true, probability: p, apply_to_samples: cfg.apply_to_samples });
  const percent = (n: number) => Math.round(n * 1000000) / 10000;

  return (
    <Card title={`${trainingLabel(proc.model.arch)} Loop Training · 루프 학습`} toggled={cfg.enabled === true} onToggle={toggle}>
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-gray-800 pb-3">
        <div className="flex flex-wrap items-center gap-2">
          {([1, 0.5] as const).map(p => {
            const selected = isC && cfg.probability === p;
            return (
              <button
                type="button"
                key={p}
                aria-pressed={selected}
                title="고정 2회와 전체 역전파로 돌아가며 입력 재주입과 중간 손실을 끕니다."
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
        <p className="text-xs text-gray-400">
          {profile.maxExits > 0
            ? '반복 대상은 중간 예측과 최종 예측을 같은 학습 목표로 평가합니다.'
            : '같은 가중치를 반복 사용하고 최종 예측으로 손실을 계산합니다.'}
        </p>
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
              label={cfg.random_depth ? '최대 통과 횟수' : '총 통과 횟수'}
              name="passes"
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
            value={percent(cfg.probability)}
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
              <option value="progress">{joint ? '참조 진행률 · Simple' : '추론 진행률 · Simple'}</option>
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
                {joint
                  ? 'Simple 기준으로 학습 Timestep 구간을 계산합니다. 모델의 실제 샘플러 일정과 다를 수 있습니다.'
                  : 'ComfyUI의 Simple 일정에서 구간을 환산합니다. 종료 지점은 제외합니다.'}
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
                  {joint ? 'Simple 참조' : '추론 기준'} {stepFrom + 1}~{stepTo} / {cfg.ref_steps}스텝
                </p>
              )}
              {inactive ? (
                <p className="text-amber-300">현재 값에서는 학습 루프를 건너뜁니다.</p>
              ) : (
                <>
                  <p>
                    {cfg.random_depth ? '추첨 시' : '적용 시'} 블록 호출 {depth} → {profile.total(depth)}회
                  </p>
                  {amount !== null && (
                    <p>
                      실제 반복 예상 약 {(amount * profile.repeatShare * 100).toFixed(1)}%<br />
                      배치 1 기준 평균 블록 호출 +{(((amount * profile.meanExtra) / depth) * 100).toFixed(1)}%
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
              `샘플은 적용 확률과 무관하게 같은 Timestep 구간에서 ${cfg.passes}회로 고정합니다.`
            ) : (
              '샘플은 일반 추론으로 생성합니다.'
            )}{' '}
            {joint ? '루프는 학습 가중치에 저장되지 않습니다. 편집 샘플은 반복 구간에서 참조 K/V를 다시 계산합니다.'
              : 'ComfyUI에서는 루프 노드를 따로 설정하세요.'}
          </p>
        </div>
      </div>
      <div className={`grid grid-cols-1 gap-5 border-t border-gray-800 pt-3 text-sm text-gray-200 md:grid-cols-2 ${paths.length ? 'xl:grid-cols-3' : ''}`}>
        <div className="min-w-0 space-y-2">
          <label className="flex cursor-pointer items-center gap-2">
            <input
              type="checkbox"
              name="random_depth"
              className="accent-blue-500"
              checked={cfg.random_depth}
              onChange={e => update({ random_depth: e.target.checked })}
            />
            Random Loop Depth · 통과 횟수 무작위 선택
          </label>
          {cfg.random_depth && (
            <div className="grid items-end gap-3 sm:grid-cols-[9rem_1fr]">
              <Numeric
                name="min_passes"
                label="최소 통과 횟수"
                value={cfg.min_passes}
                set={min_passes => update({ min_passes })}
                min={1}
                max={cfg.passes}
              />
              <p className="text-xs leading-5 text-gray-400">
                학습 적용 확률을 통과하면 최소~최대 사이에서 균등하게 뽑습니다. 같은 배치에서 선택된 이미지와 모든 반복 블록이 한 값을 공유합니다. 1회는 반복을 건너뜁니다.
              </p>
            </div>
          )}
          {cfg.random_depth && cfg.min_passes === cfg.passes && (
            <p className="text-xs text-amber-300">최소와 최대가 같아 통과 횟수가 고정됩니다.</p>
          )}
        </div>
        <div className="min-w-0 space-y-2">
          <label className="flex cursor-pointer items-center gap-2">
            <input
              type="checkbox"
              name="truncated_backprop"
              className="accent-blue-500"
              checked={truncated}
              onChange={e => update({ backprop_passes: e.target.checked ? 1 : 0 })}
            />
            Truncated Backpropagation · 마지막 K회만 역전파
          </label>
          {truncated && (
            <>
              <div className="grid items-end gap-3 sm:grid-cols-[9rem_1fr]">
                <Numeric
                  name="backprop_passes"
                  label="역전파할 통과 수 (K)"
                  value={cfg.backprop_passes}
                  set={backprop_passes => update({ backprop_passes })}
                  min={1}
                  max={cfg.passes}
                />
                <p className="text-xs leading-5 text-gray-400">
                  실제 통과 횟수가 이 값 이하면 전부 역전파합니다. 더 깊게 반복할 때는 앞쪽 계산에서 기울기를 끊어 학습 신호가 달라집니다.
                </p>
              </div>
              {cfg.backprop_passes === cfg.passes ? (
                <p className="text-xs text-amber-300">현재 횟수에서는 항상 전부 역전파합니다.</p>
              ) : injecting ? (
                <p className="text-xs leading-5 text-blue-200">
                  앞쪽 반복의 역전파는 끊지만, 다시 섞은 입력을 통해 이전 블록에 기울기가 전달될 수 있습니다.
                </p>
              ) : cfg.mode === 'layer' && cfg.first_block < cfg.last_block ? (
                <p className="text-xs leading-5 text-amber-300">
                  Layer는 블록마다 기울기를 끊습니다. 앞 블록까지 함께 학습하려면 구간 전체를 반복하는 Range를 권장합니다.
                </p>
              ) : (
                <p className="text-xs leading-5 text-amber-300">
                  역전파가 끊기면 해당 이미지의 기울기가 반복 구간 앞의 블록까지 전달되지 않을 수 있습니다.
                </p>
              )}
            </>
          )}
        </div>
        {paths.length > 0 && (
          <div className="min-w-0 self-start rounded-md border border-gray-700 bg-gray-950 px-3 py-2 text-xs md:col-span-2 xl:col-span-1">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold">반복 대상 이미지의 통과 순서</span>
              <span className="flex items-center gap-1.5 text-gray-300">
                <span className="h-2 w-3 rounded-sm border border-amber-500 bg-amber-500/20" />
                순전파만
                <span className="ml-1 h-2 w-3 rounded-sm bg-blue-400" />
                역전파 포함
              </span>
            </div>
            <ul className="space-y-1.5 tabular-nums" aria-live="polite">
              {paths.map(({ passes, forwardOnly, backward, blocks }) => (
                <li key={passes} className="flex items-center gap-3">
                  <span className="w-7 shrink-0">{passes}회</span>
                  <span className="flex flex-1 gap-1" aria-hidden="true">
                    {Array.from({ length: cfg.passes }, (_, i) => (
                      <span
                        key={i}
                        className={`h-2 flex-1 rounded-sm ${
                          i >= passes ? 'bg-gray-800' : i < forwardOnly ? 'border border-amber-500 bg-amber-500/20' : 'bg-blue-400'
                        }`}
                      />
                    ))}
                  </span>
                  <span className="sr-only">{`앞 ${forwardOnly}회는 순전파만 수행합니다.`}</span>
                  <span className="shrink-0 text-blue-200">{`역전파 ${backward}회`}</span>
                  <span className="w-24 shrink-0 text-right text-gray-400">{`블록 호출 ${blocks}회`}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
      <div className="grid grid-cols-1 gap-5 border-t border-gray-800 pt-3 text-sm text-gray-200 md:grid-cols-2">
        <div className="min-w-0 space-y-2">
          <label className="flex cursor-pointer items-center gap-2">
            <input
              type="checkbox"
              name="input_injection"
              className="accent-blue-500"
              checked={cfg.input_injection}
              onChange={e => update({ input_injection: e.target.checked })}
            />
            Input Injection · 입력 재주입
          </label>
          {cfg.input_injection && (
            <>
              <div className="grid items-end gap-3 sm:grid-cols-[9rem_1fr]">
                <Numeric
                  name="input_injection_strength"
                  label="처음 입력 비율 (%)"
                  value={percent(cfg.input_injection_strength)}
                  set={n => update({ input_injection_strength: n / 100 })}
                  min={0}
                  max={100}
                  step={0.1}
                />
                <p className="text-xs leading-5 text-gray-400">
                  두 번째 통과부터 {cfg.mode === 'layer' ? '각 블록의 처음 입력' : '구간 시작 블록의 처음 입력'}을
                  이전 결과에 섞습니다. 샘플에 루프를 적용하면 같은 비율을 씁니다.
                </p>
              </div>
              {cfg.input_injection_strength === 1 && (
                <p className="text-xs text-amber-300">100%에서는 매번 처음 입력으로 다시 시작합니다.</p>
              )}
              {!injecting && <p className="text-xs text-amber-300">0%에서는 입력을 다시 섞지 않습니다.</p>}
            </>
          )}
        </div>
        <div className="min-w-0 space-y-2">
          <label className="flex cursor-pointer items-center gap-2">
            <input
              type="checkbox"
              name="deep_supervision"
              className="accent-blue-500"
              checked={cfg.deep_supervision}
              onChange={e => update({ deep_supervision: e.target.checked })}
            />
            Deep Supervision · 중간 손실
          </label>
          {cfg.deep_supervision && (
            <>
              <div className="grid items-end gap-3 sm:grid-cols-[9rem_1fr]">
                <Numeric
                  name="deep_supervision_weight"
                  label="중간 손실 총 비중 (%)"
                  value={percent(cfg.deep_supervision_weight)}
                  set={n => update({ deep_supervision_weight: n / 100 })}
                  min={0}
                  max={100}
                  step={0.1}
                />
                <p className="text-xs leading-5 text-gray-400">
                  {cfg.mode === 'layer' ? '끝 블록의 중간 통과' : '구간의 중간 통과'} 중 역전파하는 결과만 균등하게 반영합니다.
                  중간 예측이 없으면 최종 손실만 사용합니다.
                </p>
              </div>
              {!error && (profile.maxExits > 0 ? (
                <p className="text-xs leading-5 text-blue-200" aria-live="polite">
                  {`최종 ${percent(1 - cfg.deep_supervision_weight)}% · 중간 합계 ${percent(cfg.deep_supervision_weight)}% · 중간 예측 최대 ${profile.maxExits}개`}
                  <br />
                  {`뒤쪽 블록을 최대 ${profile.maxTailCalls}회 더 호출하고 출력층을 다시 계산합니다. 위 호출 수에 포함되며 학습 시간과 VRAM 사용량이 늘 수 있습니다.`}
                </p>
              ) : (
                <p className="text-xs text-amber-300" role="status">
                  {cfg.backprop_passes === 1
                    ? 'K가 1이면 최종 통과만 역전파합니다. 중간 손실을 쓰려면 K를 2 이상으로 늘리거나 역전파 제한을 끄세요.'
                    : '중간 손실은 비중이 0%보다 크고 2회 이상 통과할 때 적용됩니다.'}
                </p>
              ))}
            </>
          )}
        </div>
      </div>
    </Card>
  );
}
