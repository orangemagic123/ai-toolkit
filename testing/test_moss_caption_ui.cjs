// Run: node testing/test_moss_caption_ui.cjs (after installing UI dependencies).
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('../ui/node_modules/typescript');
const YAML = require('../ui/node_modules/yaml');

const file = path.join(__dirname, '../ui/src/app/jobs/new/jobConfig.ts');
const compiled = ts.transpileModule(fs.readFileSync(file, 'utf8'), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 },
}).outputText;
const moduleExports = {};
vm.runInNewContext(compiled, {
  exports: moduleExports,
  require: name => {
    if (name === '@/helpers/basic') return { isMac: () => false };
    if (name === '@/helpers/defaultSamples') return { defaultSampleConfig: {} };
    throw new Error(`Unexpected dependency: ${name}`);
  },
});
const { defaultJobConfig, defaultDatasetConfig, migrateJobConfig } = moduleExports;
const clone = value => JSON.parse(JSON.stringify(value));
const migrate = dataset => {
  const job = clone(defaultJobConfig);
  job.config.process[0].datasets = [dataset];
  return clone(migrateJobConfig(job).config.process[0].datasets[0]);
};

assert.deepEqual(clone(defaultDatasetConfig.caption_length_weights), { short: 1, medium: 1, long: 1 });
const tagsOnly = migrate({
  folder_path: 'C:/images',
  caption_format: 'moss_json',
  caption_mode: 'mixed',
  mixed_weights: { tags: 1 },
  caption_length_weights: { long: 70 },
});
assert.deepEqual(tagsOnly.mixed_weights, { tags: 1, nl: 0, tags_nl: 0, nl_tags: 0 });
assert.deepEqual(tagsOnly.caption_length_weights, { short: 0, medium: 0, long: 70 });
const custom = migrate({ ...tagsOnly, caption_length_weights: { short: 10, medium: 20, long: 70 } });
assert.deepEqual(custom.caption_length_weights, { short: 10, medium: 20, long: 70 });
assert.deepEqual(migrate(clone(custom)), custom, 'saving/loading twice must not reactivate disabled choices');
const legacy = migrate({ folder_path: 'C:/images', caption_mode: 'mixed' });
assert.deepEqual(legacy.mixed_weights, { tags: 40, nl: 30, tags_nl: 20, nl_tags: 10 });
assert.deepEqual(legacy.caption_length_weights, { short: 1, medium: 1, long: 1 });
assert.equal(tagsOnly.caption_ext, 'json');
assert.equal(tagsOnly.mask_watermarks, false);
assert.equal(defaultDatasetConfig.mask_watermarks, false);

// Exercise the real form handlers, so a displayed option must update the
// dataset config consumed by training (rather than only render a label).
const loadModule = (relative, dependencies = {}) => {
  const source = fs.readFileSync(path.join(__dirname, relative), 'utf8');
  const compiled = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX },
  }).outputText;
  const exports = {};
  vm.runInNewContext(compiled, {
    exports,
    require: name => {
      if (Object.hasOwn(dependencies, name)) return dependencies[name];
      if (name === 'react/jsx-runtime') return require('../ui/node_modules/react/jsx-runtime');
      throw new Error(`Unexpected dependency: ${name}`);
    },
  });
  return exports;
};
const captionConfig = loadModule('../ui/src/app/jobs/new/captionConfig.ts');
const animaLoop = loadModule('../ui/src/utils/animaLoop.ts');
const AnimaLoop = loadModule('../ui/src/app/jobs/new/AnimaLoop.tsx', {
  '@/components/Card': 'section', '@/utils/animaLoop': animaLoop,
}).default;
const acceleration = loadModule('../ui/src/utils/animaOptimizations.ts', { './animaLoop': animaLoop });
const topk = loadModule('../ui/src/utils/topkLora.ts', { '@/utils/animaLoop': animaLoop });
const AnimaOptimizations = loadModule('../ui/src/app/jobs/new/AnimaOptimizations.tsx', {
  '@/components/Card': 'section',
  '@/utils/animaLoop': animaLoop,
  '@/utils/animaOptimizations': acceleration,
  '@/utils/topkLora': topk,
}).default;
const proc = clone(defaultJobConfig.config.process[0]);
const accelForm = () => AnimaOptimizations({
  processConfig: proc, onChange: cfg => { proc.train.anima_optimizations = clone(cfg); },
});
assert.equal(accelForm(), null, 'other architectures do not display Anima acceleration');
proc.model.arch = 'anima:2.9b';
assert.equal(accelForm().props.toggled, false);
accelForm().props.onToggle(true);
assert.equal(proc.train.anima_optimizations.attention, 'auto');
assert.equal(proc.train.anima_optimizations.cache_conditioning, false);
assert.equal(proc.train.anima_optimizations.cache_batch_size, 8);
assert.equal(proc.train.anima_optimizations.rs_memory, false);
assert.equal(proc.train.anima_optimizations.rs_replay, false);
assert.equal(proc.train.anima_optimizations.rs_lora, false);
assert.equal(proc.train.anima_optimizations.rs_norm, false);
assert.equal(proc.train.anima_optimizations.rs_reserve_mib, 2048);
for (const invalid of [-1, 0.5, 1048577, '2048', null, true]) {
  proc.train.anima_optimizations.rs_reserve_mib = invalid;
  assert.match(acceleration.animaOptimizationError(proc), /VRAM/);
}
proc.train.anima_optimizations.rs_reserve_mib = 2048;
for (const key of ['rs_lora', 'rs_memory', 'rs_replay', 'rs_norm']) {
  proc.train.anima_optimizations[key] = 'true';
  assert.ok(acceleration.animaOptimizationError(proc));
  proc.train.anima_optimizations[key] = false;
}
proc.train.anima_optimizations.cache_batch_size = 0;
assert.ok(acceleration.animaOptimizationError(proc));
proc.train.anima_optimizations.cache_batch_size = 8;
proc.train.anima_optimizations.cache_conditioning = true;
assert.equal(acceleration.animaOptimizationError(proc), null);
assert.equal(captionConfig.captionSettingsErrors({ caption_format: 'moss_json', shuffle_caption: true,
  token_dropout_rate: .3, random_triggers: ['red'] }, proc.train).length, 0);
proc.model.model_kwargs.train_text_conditioner = true;
assert.ok(acceleration.animaOptimizationError(proc));
proc.model.model_kwargs.train_text_conditioner = false;
proc.train.anima_optimizations.caption_variants = 0;
assert.ok(acceleration.animaOptimizationError(proc));
proc.train.anima_optimizations.caption_variants = 4;
proc.model.arch = 'flux';
assert.ok(acceleration.animaOptimizationError(proc));
const fields = { SelectInput: 'select-field', NumberInput: 'number-field', TextInput: 'text-field', Checkbox: 'switch' };
const CaptionSettings = loadModule('../ui/src/app/jobs/new/CaptionSettings.tsx', {
  './captionConfig': captionConfig,
  '@/components/formInputs': fields,
}).default;
const elements = tree => {
  if (Array.isArray(tree)) return tree.flatMap(elements);
  if (!tree || typeof tree !== 'object') return [];
  return [tree, ...elements(tree.props?.children)];
};
const JointTopK = loadModule('../ui/src/app/jobs/new/TopKLoRA.tsx', {
  '@/components/Card': 'section', '@/utils/topkLora': topk, '@/utils/animaLoop': animaLoop,
}).default;
const jointVariants = ['krea2', 'krea2:turbo', 'krea2:o_edit', 'krea2:o_edit_turbo',
  'moss_image', 'moss_image:base', 'moss_image:edit', 'moss_image:base_edit'];
const lpl = loadModule('../ui/src/utils/decoderLoss.ts', { './animaLoop': animaLoop });
const previousWeight = { current: 1 };
const DecoderLoss = loadModule('../ui/src/app/jobs/new/DecoderLoss.tsx', {
  react: { useRef: () => previousWeight },
  '@/components/Card': 'section',
  '@/components/formInputs': { NumberInput: 'number' },
  '@/utils/animaLoop': animaLoop,
  '@/utils/decoderLoss': lpl,
}).default;
for (const arch of ['anima', 'anima:2.9b', ...jointVariants]) {
  const p = clone(defaultJobConfig.config.process[0]);
  p.model.arch = arch;
  p.datasets = [{ caption_format: 'moss_json', mask_watermarks: true }];
  p.train.anima_loop = { ...animaLoop.defaultAnimaLoop, enabled: true, deep_supervision: true };
  p.train.anima_optimizations = { enabled: true, rs_memory: true, rs_replay: true, rs_norm: true, rs_lora: true };
  const loop = clone(p.train.anima_loop);
  const rs = clone(p.train.anima_optimizations);
  previousWeight.current = 1;
  const render = () => DecoderLoss({ processConfig: p, onChange: (key, value) => { p.train[key] = value; } });
  assert.equal(render().props.toggled, false);
  assert.equal(lpl.decoderLossError(p), null);
  render().props.onToggle(true);
  const savedLpl = YAML.parse(YAML.stringify(p)).train;
  for (const key of lpl.decoderLossKeys) {
    assert.equal(savedLpl[key], key === 'decoder_loss_weight' ? 1 : lpl.decoderLossDefaults[key]);
  }
  const inputs = () => elements(render()).filter(n => n.type === 'number').map(n => n.props);
  assert.deepEqual(inputs().map(i => i.value), [1, .5, 512, 2]);
  const help = JSON.stringify(render().props.children);
  assert.match(help, /Auto Mask Watermarks/);
  assert.match(help, /겹치지 않습니다/);
  assert.match(help, arch.startsWith('moss_image') ? /FLUX\.2/ : /Qwen-Image/);
  [.5, .75, 384, 1].forEach((v, i) => inputs()[i].onChange(v));
  assert.deepEqual(inputs().map(i => i.value), [.5, .75, 384, 1]);
  assert.equal(lpl.decoderLossError(clone(p)), null);
  assert.deepEqual(p.train.anima_loop, loop);
  assert.deepEqual(p.train.anima_optimizations, rs);
  for (const [key, value] of [
    ['weight', -1], ['weight', true], ['weight', null], ['weight', NaN], ['weight', Infinity],
    ['sigma_max', 0], ['sigma_max', 1.1], ['crop_size', 127], ['crop_size', 145], ['crops', 0], ['crops', 1.5],
  ]) {
    const bad = clone(p);
    bad.train['decoder_loss_' + key] = value;
    assert.ok(lpl.decoderLossError(bad), key);
  }
  render().props.onToggle(false);
  assert.equal(p.train.decoder_loss_weight, 0);
  render().props.onToggle(true);
  assert.equal(p.train.decoder_loss_weight, .5);
  p.model.arch = 'flux';
  assert.equal(render(), null);
  assert.ok(lpl.decoderLossError(p));
}
console.log('Decoder LPL controls, validation, watermark and loop hints passed');
for (const arch of jointVariants) {
  const moss = arch.startsWith('moss');
  const depth = moss ? 42 : 28;
  const job = clone(defaultJobConfig);
  const p = job.config.process[0];
  Object.assign(p.model, { arch, compile: true, block_compile: true, layer_offloading: false, quantize: false });
  Object.assign(p.train, { dtype: 'bf16', train_text_encoder: false, train_unet: true, gradient_checkpointing: true });
  p.network = topk.topkTargetChange(p.network, 'topklora');
  assert.equal(animaLoop.animaDepth(arch), depth);
  const loop = () => AnimaLoop({ processConfig: p, onChange: c => { p.train.anima_loop = clone(c); } });
  const accel = () => AnimaOptimizations({
    processConfig: p, onChange: c => { p.train.anima_optimizations = clone(c); },
  });
  const target = () => JointTopK({ processConfig: p, onChange: c => { p.network.topk_lora = clone(c); } });
  assert.ok(loop().props.title.includes(moss ? 'MOSS-Image' : 'Krea 2'));
  assert.ok(accel().props.title.includes(moss ? 'MOSS-Image' : 'Krea 2'));
  loop().props.onToggle(true);
  accel().props.onToggle(true);
  const opt = () => p.train.anima_optimizations;
  assert.equal(opt().fuse_qkv, false);
  assert.equal(elements(accel()).some(n => String(n.props.children).includes('QKV 통합 · GQA')), !moss);
  for (const value of ['topklora', 'topk_hybrid']) {
    p.network = topk.topkTargetChange(p.network, value);
    for (const mode of ['fold', 'route']) {
      Object.assign(p.train.anima_loop, { mode: 'range', first_block: 0, last_block: depth - 1,
        passes: 3, random_depth: true, min_passes: 1, backprop_passes: 1, apply_to_samples: true,
        input_injection: true, deep_supervision: true, deep_supervision_weight: .18 });
      const fields = () => elements(accel());
      fields().find(n => n.props.name === 'fold_mode').props.onChange({ target: { value: mode } });
      const toggle = () => fields().find(n => n.props.name === 'rs_all').props.onClick();
      if (!opt().rs_memory) toggle();
      assert.ok(opt().rs_memory && opt().rs_replay && opt().rs_norm && opt().rs_lora);
      assert.equal(opt().fold_mode, mode);
      const has = text => fields().some(n => String(n.props.children).includes(text));
      assert.ok(has(depth + ' → ' + depth + '~' + depth * 3));
      assert.ok(has(moss ? '1/16 토큰 27~81회' : '1/16 토큰 18~54회'));
      assert.ok(elements(loop()).some(n => n.props?.name === 'input_injection' && n.props.checked));
      assert.ok(elements(loop()).some(n => n.props?.name === 'deep_supervision' && n.props.checked));
      assert.ok(elements(loop()).some(n => String(n.props?.children).includes('K가 1이면')));
      Object.assign(p.train.anima_loop, { last_block: 17, first_block: 10, backprop_passes: 2 });
      assert.ok(has(moss ? '42 → 42~82회' : '28 → 28~54회'));
      assert.ok(has(moss ? '1/16 토큰 27~58회' : '1/16 토큰 18~38회'));
      assert.ok(has('중간 예측 최대 1개'));
      Object.assign(p.train.anima_loop, { last_block: depth - 1, first_block: 0 });
      assert.ok(elements(target()).some(n => n.props.children === 'Joint Attention · K + V'));
      elements(target()).find(n => n.type === 'select' && n.props.value === p.network.topk_lora.target)
        .props.onChange({ currentTarget: { value: 'cross_kv' } });
      assert.equal(p.network.topk_lora.target, 'cross_kv');
      assert.equal(topk.topkError(p), null);
      assert.equal(animaLoop.animaLoopError(p), null);
      assert.equal(acceleration.animaOptimizationError(p), null);
      const copy = migrateJobConfig(clone(job)).config.process[0];
      assert.deepEqual(clone(copy.train.anima_loop), clone(p.train.anima_loop));
      assert.deepEqual(clone(copy.train.anima_optimizations), clone(opt()));
      assert.deepEqual(clone(copy.network.topk_lora), clone(p.network.topk_lora));
      p.train.anima_loop.last_block++;
      assert.ok(animaLoop.animaLoopError(p));
      p.train.anima_loop.last_block--;
      p.network.network_kwargs = { exclude_layer_groups: ['self_attn'] };
      assert.ok(topk.topkError(p));
      p.network.network_kwargs = {};
      if (value === 'topk_hybrid') {
        p.network.topk_lora.target = 'attn_mlp';
        assert.match(topk.topkError(p), /LoKr/);
        p.network.topk_lora.target = 'cross_kv';
      }
      toggle();
      assert.ok(!opt().rs_memory && !opt().rs_replay && !opt().rs_norm && !opt().rs_lora);
    }
  }
}
assert.equal(animaLoop.animaDepth('krea2:unknown'), 0);
assert.equal(animaLoop.animaDepth('moss_image:unknown'), 0);
console.log('Krea 2 and MOSS-Image UI: eight variants, loop depth, RS, TopK targets, reduced grids and round-trip passed');

// Simulate reopening a pre-RS job, selecting the switches and saving it again.
const oldJob = clone(defaultJobConfig);
const legacyProc = oldJob.config.process[0];
legacyProc.model.arch = 'anima';
legacyProc.train.anima_optimizations = { enabled: true, attention: 'flash', caption_variants: 6 };
legacyProc.train.dtype = 'bf16';
legacyProc.network = { type: 'lora', linear: 32 };
const savedJob = migrateJobConfig(clone(oldJob));
const rsProc = savedJob.config.process[0];
const rsFields = () => elements(AnimaOptimizations({
  processConfig: rsProc, onChange: cfg => { rsProc.train.anima_optimizations = clone(cfg); },
}));
const rsInput = name => rsFields().find(n => n.type === 'input' && n.props.name === name)?.props;
assert.equal(rsInput('rs_reserve_mib'), undefined);
for (const name of ['rs_memory', 'rs_replay', 'rs_lora', 'rs_norm']) {
  assert.equal(rsInput(name).checked, false);
  rsInput(name).onChange({ target: { checked: true } });
  assert.equal(rsInput(name).checked, true);
}
assert.equal(rsInput('rs_reserve_mib').value, 2048);
rsInput('rs_reserve_mib').onChange({ target: { value: '3072' } });
const restored = migrateJobConfig(clone(savedJob)).config.process[0];
assert.deepEqual(clone(restored.train.anima_optimizations), {
  ...clone(acceleration.defaultAnimaOptimizations), ...legacyProc.train.anima_optimizations,
  rs_memory: true, rs_replay: true, rs_lora: true, rs_norm: true, rs_reserve_mib: 3072,
});
assert.equal(acceleration.animaOptimizationError(restored), null);
const skipWarning = () => rsFields().some(n => String(n.props?.children).includes('RS 가속을 건너뜁니다'));
assert.equal(skipWarning(), false);
rsProc.model.arch = 'anima:2.9b';
assert.equal(skipWarning(), true);
rsProc.model.arch = 'anima';
rsProc.network.type = 'lokr';
assert.equal(skipWarning(), false);
const rsAll = () => rsFields().find(n => n.type === 'button' && n.props.name === 'rs_all')?.props;
const rsText = text => rsFields().some(n => String(n.props?.children).includes(text));
for (const alias of ['weight_decompose', 'dora_wd']) {
  const legacy = clone(savedJob);
  legacy.config.process[0].network = { type: 'lokr', [alias]: true };
  assert.equal(migrateJobConfig(legacy).config.process[0].network.use_dora, true);
  legacy.config.process[0].network.use_dora = false;
  assert.equal(migrateJobConfig(legacy).config.process[0].network.use_dora, false);
}
assert.ok(rsAll());
assert.ok(rsText('LoKr 중간값 절약'));
rsProc.network.use_dora = true;
rsProc.network.linear = 9999999999;  // Full LoKr has no LoRA rank limit
rsProc.network.lokr_full_rank = true;
assert.equal(skipWarning(), false);
assert.ok(rsText('LoKr + DoRA 중간값 절약'));
assert.ok(rsText('셀프 어텐션 재사용을 건너뜁니다'));
const beforeRS = clone(rsProc);
rsAll().onClick();
for (const key of ['rs_memory', 'rs_replay', 'rs_lora', 'rs_norm'])
  assert.equal(rsProc.train.anima_optimizations[key], false);
assert.equal(rsAll().children, 'RS 4종 켜기');
rsAll().onClick();
assert.deepEqual(clone(rsProc), beforeRS, 'RS switches preserve other job options');
assert.deepEqual(clone(migrateJobConfig(clone(savedJob)).config.process[0]), beforeRS);
rsProc.network.lokr_full_rank = false;
rsProc.network.linear = 8;
assert.equal(skipWarning(), false);
const originalModel = clone(rsProc.model);
Object.assign(rsProc.model, { compile: true, block_compile: true, compile_dynamic: true, quantize: false });
assert.equal(rsText('셀프 어텐션 재사용을 건너뜁니다'), false);
rsProc.model.compile_dynamic = false;
assert.ok(rsText('셀프 어텐션 재사용을 건너뜁니다'));
rsProc.model = originalModel;
rsProc.network.topk_lora = { rank: 4 };
assert.equal(skipWarning(), false);
assert.ok(rsText('LoKr + DoRA + TopKLoRA'));
assert.ok(rsText('Rank 4 · K 4 · STE'));
assert.ok(rsText('모든 특징을 통과'));
rsProc.network.use_dora = false;
assert.equal(skipWarning(), true);
assert.equal(rsAll(), undefined);
assert.ok(rsText('Use DoRA · LoKr'));
rsProc.network.use_dora = true;
delete rsProc.network.topk_lora;
const loopForm = () => AnimaLoop({
  processConfig: rsProc, onChange: cfg => { rsProc.train.anima_loop = clone(cfg); },
});
const loopField = name => {
  const field = elements(loopForm()).find(n => n.props?.name === name);
  if (typeof field?.type !== 'function') return field?.props;
  return elements(field.type(field.props)).find(n => n.type === 'input')?.props;
};
const loopNumber = (name, valueAsNumber) => loopField(name).onChange({ currentTarget: { valueAsNumber } });
const loopSwitch = (name, checked) => loopField(name).onChange({ target: { checked } });
const foldOption = mode => rsFields().find(n => n.type === 'option' && n.props.value === mode)?.props;
const noLoop = clone(rsProc);
loopForm().props.onToggle(true);
assert.equal(skipWarning(), false);
assert.ok(rsText('28 → 36회'));
assert.ok(rsText('RS 4/4 선택'));
assert.equal(loopField('random_depth').checked, false);
assert.equal(loopField('truncated_backprop').checked, false);
assert.equal(loopField('min_passes'), undefined);
assert.equal(loopField('backprop_passes'), undefined);
assert.equal(loopField('input_injection').checked, false);
assert.equal(loopField('deep_supervision').checked, false);
assert.equal(loopField('input_injection_strength'), undefined);
assert.equal(loopField('deep_supervision_weight'), undefined);
loopSwitch('input_injection', true);
loopSwitch('deep_supervision', true);
assert.equal(loopField('input_injection_strength').value, 10);
assert.equal(loopField('deep_supervision_weight').value, 20);
loopNumber('input_injection_strength', 12.5);
loopNumber('deep_supervision_weight', 25);
assert.equal(rsProc.train.anima_loop.input_injection_strength, .125);
assert.equal(rsProc.train.anima_loop.deep_supervision_weight, .25);
assert.ok(rsText('28 → 46회'));
assert.ok(elements(loopForm()).some(n => String(n.props?.children).includes('최종 75%')));
assert.equal(animaLoop.animaLoopError(rsProc), null);
assert.deepEqual(clone(migrateJobConfig(YAML.parse(YAML.stringify(savedJob))).config.process[0].train.anima_loop),
  clone(rsProc.train.anima_loop));
loopSwitch('deep_supervision', false);
loopSwitch('input_injection', false);
loopNumber('passes', 4);
loopSwitch('random_depth', true);
loopSwitch('truncated_backprop', true);
loopNumber('backprop_passes', 2);
assert.equal(loopField('min_passes').max, 4);
assert.equal(loopField('backprop_passes').max, 4);
assert.ok(rsText('28 → 28~52회') && rsText('마지막 최대 2회'));
assert.ok(elements(loopForm()).some(n => String(n.props?.children).includes('Layer는 블록마다')));
const profile = animaLoop.loopProfile(rsProc.train.anima_loop);
assert.equal(profile.meanExtra, 12);
const supervisedProfile = animaLoop.loopProfile({ ...rsProc.train.anima_loop, deep_supervision: true });
assert.equal(supervisedProfile.maxExits, 1);
assert.equal(supervisedProfile.meanExtra, 19.5);
assert.equal(supervisedProfile.total(28), '28~62');
assert.equal(supervisedProfile.total(40), '40~86');
assert.deepEqual(clone(supervisedProfile.breakdown(28)).map(x => x.blocks), [28, 46, 54, 62]);
assert.equal(profile.repeatShare, .75);
assert.deepEqual(clone(profile.breakdown(28)), [
  { passes: 1, forwardOnly: 0, backward: 1, blocks: 28 },
  { passes: 2, forwardOnly: 0, backward: 2, blocks: 36 },
  { passes: 3, forwardOnly: 1, backward: 2, blocks: 44 },
  { passes: 4, forwardOnly: 2, backward: 2, blocks: 52 },
]);
assert.equal(elements(loopForm()).filter(n => n.type === 'li').length, 4);
assert.ok(elements(loopForm()).some(n => n.props?.children === '블록 호출 52회'));
loopNumber('min_passes', 2);
assert.equal(elements(loopForm()).filter(n => n.type === 'li').length, 3);
assert.ok(rsText('28 → 36~52회'));
assert.equal(animaLoop.animaLoopError(rsProc), null);
const savedDepth = clone(rsProc.train.anima_loop);
for (const invalid of [
  { random_depth: 1 }, { min_passes: 0 }, { min_passes: 5 }, { min_passes: 2.1 },
  { backprop_passes: -1 }, { backprop_passes: 5 }, { backprop_passes: 1.1 }, { backprop_passes: true },
  { input_injection: 1 }, { input_injection_strength: -.01 }, { input_injection_strength: 1.01 },
  { deep_supervision: 'true' }, { deep_supervision_weight: 1 }, { deep_supervision_weight: NaN },
]) {
  rsProc.train.anima_loop = { ...savedDepth, ...invalid };
  assert.ok(animaLoop.animaLoopError(rsProc), JSON.stringify(invalid));
}
rsProc.train.anima_loop = savedDepth;
loopSwitch('random_depth', false);
assert.ok(rsText('28 → 52회'));
assert.equal(loopField('backprop_passes').value, 2);
loopSwitch('truncated_backprop', false);
assert.equal(rsProc.train.anima_loop.backprop_passes, 0);
assert.equal(elements(loopForm()).filter(n => n.type === 'li').length, 0);
loopSwitch('random_depth', true);
loopSwitch('truncated_backprop', true);
assert.equal(loopField('min_passes').value, 2);
assert.equal(foldOption('fold').disabled, false);
assert.equal(foldOption('route').disabled, false);
assert.equal(acceleration.animaOptimizationError(rsProc), null);
loopSwitch('input_injection', true);
loopSwitch('deep_supervision', true);
elements(loopForm()).find(n => n.type === 'button' && n.props.children === 'C 혼합 · 50%').props.onClick();
assert.equal(rsProc.train.anima_loop.probability, .5);
assert.equal(rsProc.train.anima_loop.random_depth, false);
assert.equal(rsProc.train.anima_loop.input_injection, false);
assert.equal(rsProc.train.anima_loop.deep_supervision, false);
assert.equal(rsProc.train.anima_loop.backprop_passes, 0);
assert.deepEqual(rsProc.train.anima_optimizations, noLoop.train.anima_optimizations);
Object.assign(rsProc.train.anima_loop, { mode: 'range', first_block: 0, last_block: 3, passes: 4 });
assert.ok(rsText('28 → 40회'));
const withLoop = clone(rsProc);
rsAll().onClick();
assert.ok(rsText('RS 0/4 선택'));
assert.equal(rsAll().children, 'RS 4종 켜기');
rsAll().onClick();
assert.deepEqual(clone(migrateJobConfig(clone(savedJob)).config.process[0]), withLoop);
assert.equal(rsInput('rs_reserve_mib').value, 3072);
rsProc.train.anima_loop.probability = 0;
assert.ok(rsText('현재 설정에서는 반복 없음'));
rsProc.train.anima_loop = { enabled: true }; // old minimal YAML uses the same defaults
rsProc.network = clone(restored.network);
assert.ok(rsText('28 → 36회'));
assert.equal(skipWarning(), false);
assert.ok(rsAll());
rsProc.network = clone(noLoop.network);
rsProc.network.topk_lora = { rank: 4 };
assert.equal(skipWarning(), false);
assert.ok(rsAll());
for (const mode of ['topklora', 'topk_hybrid']) {
  rsProc.network = topk.topkTargetChange(clone(restored.network), mode);
  assert.equal(topk.topkError(rsProc), null);
  assert.equal(rsProc.network.use_dora, mode === 'topk_hybrid');
  assert.equal(skipWarning(), false);
  assert.ok(rsText('28 → 36회') && rsText('RS 4/4 선택'));
  assert.ok(rsText('Cross-Attention · V') && rsText('Rank 128 · K 64 → 16 · STE'));
  assert.ok(rsText('softmax'));
  assert.ok(rsText(mode === 'topklora' ? 'TopKLoRA 중간값 절약' : 'TopKLoRA 및 LoKr + DoRA 중간값 절약'));
  Object.assign(rsProc.network.topk_lora, { gradient: 'hard', rank: 512, k: 8, k_start: 8 });
  Object.assign(rsProc.train.anima_loop, { mode: 'range', first_block: 0, last_block: 3, passes: 4 });
  assert.ok(rsText('28 → 40회') && rsText('Rank 512 · K 8 · Hard') && rsText('불리언 마스크'));
  assert.ok(!rsText('Rank 128을 넘는 MLP'));
  rsProc.network.topk_lora.target = 'attn_mlp';
  assert.ok(rsText('Rank 128을 넘는 MLP'));
  rsProc.network.topk_lora.rank = 128;
  assert.ok(rsText('MLP의 두 투영'));
  rsProc.network.topk_lora.rank = 512;
  const previous = clone(rsProc);
  rsAll().onClick();
  assert.ok(rsText('RS 0/4 선택'));
  rsAll().onClick();
  assert.deepEqual(clone(rsProc), previous);
  assert.deepEqual(clone(migrateJobConfig(clone(savedJob)).config.process[0]), previous);
  rsProc.network.topk_lora.k = 513;
  assert.ok(skipWarning());
  assert.equal(rsAll(), undefined);
  rsProc.train.anima_loop = { enabled: true };
}
rsProc.network = { type: 'topklora' };
assert.ok(rsAll() && rsText('Rank 128 · K 64 → 16 · STE'));
const stepSettings = clone(rsProc.train);
Object.assign(rsProc.train, { train_duration_unit: 'steps', steps: 1 });
assert.ok(rsText('Rank 128 · K 16 · STE'));
rsProc.train.train_duration_unit = 'epochs';
assert.ok(rsText('Rank 128 · K 64 → 16 · STE'));
rsProc.train = stepSettings;
rsProc.network.use_dora = true;
assert.ok(skipWarning());
rsProc.network = clone(noLoop.network);
loopForm().props.onToggle(false);
assert.equal(foldOption('fold').disabled, false);
assert.ok(!rsText('28 → 36회'));
delete rsProc.train.anima_loop;
assert.deepEqual(clone(rsProc), noLoop);
console.log('Anima Loop + RS UI: LoRA, LoKr + DoRA, standalone and hybrid TopKLoRA, toggles and round-trip passed');
rsProc.network.type = 'lora';
assert.equal(skipWarning(), false);
assert.ok(rsText('DoRA 중간값 절약'));
rsProc.network = clone(restored.network);
assert.ok(rsText('LoRA 중간값 절약'));
rsInput('rs_memory').onChange({ target: { checked: false } });
assert.equal(rsInput('rs_reserve_mib'), undefined);
assert.equal(rsProc.train.anima_optimizations.rs_reserve_mib, 3072);
// Token reduction changes training behavior. It must stay disabled for old jobs.
const foldSelect = () => rsFields().find(n => n.type === 'select' && n.props.name === 'fold_mode')?.props;
rsProc.network.type = 'lora';
rsProc.train.steps = 35;
assert.equal(foldSelect().value, 'off');
assert.equal(rsInput('fold_dense_tail'), undefined);
assert.equal(acceleration.animaOptimizationError(rsProc), null);
foldSelect().onChange({ target: { value: 'fold' } });
assert.equal(rsInput('fold_dense_tail').max, 34);
assert.equal(rsInput('fold_dense_tail').value, 0);
assert.equal(rsInput('fold_direct').checked, false);
rsInput('fold_dense_tail').onChange({ target: { value: '11' } });
rsInput('fold_direct').onChange({ target: { checked: true } });
assert.ok(rsFields().some(el => String(el.props?.children).includes('처음 24스텝')));
assert.ok(rsFields().some(el => el.props?.role === 'note'));
const foldJob = migrateJobConfig(clone(savedJob));
const foldProc = foldJob.config.process[0];
assert.equal(foldProc.train.anima_optimizations.fold_mode, 'fold');
assert.equal(foldProc.train.anima_optimizations.fold_dense_tail, 11);
assert.equal(foldProc.train.anima_optimizations.fold_direct, true);
assert.equal(foldProc.train.anima_optimizations.rs_norm, true);
assert.equal(acceleration.animaOptimizationError(foldProc), null);
foldSelect().onChange({ target: { value: 'route' } });
assert.equal(foldSelect().value, 'route');
assert.equal(rsInput('fold_dense_tail').value, 11);
assert.equal(acceleration.animaOptimizationError(rsProc), null);
for (const patch of [
  { fold_mode: 'other' }, { fold_direct: 1 }, { fold_dense_tail: false }, { fold_dense_tail: -1 },
  { fold_dense_tail: 0.5 }, { fold_dense_tail: 35 }, { fold_dense_tail: 2147483648 },
]) {
  const other = clone(rsProc);
  Object.assign(other.train.anima_optimizations, patch);
  assert.ok(acceleration.animaOptimizationError(other), JSON.stringify(patch));
}
const beforeCombined = clone(rsProc);
rsInput('rs_memory').onChange({ target: { checked: true } });
rsInput('fold_direct').onChange({ target: { checked: false } });
for (const network of [
  { type: 'lora' }, { type: 'lokr', lokr_full_rank: true, linear: 9999999999 },
  { type: 'lora', use_dora: true }, { type: 'lokr', use_dora: true },
  { type: 'topklora' }, { type: 'lokr', use_dora: true, topk_lora: { rank: 128, k: 16 } },
]) {
  rsProc.network = clone(network);
  for (const mode of ['layer', 'range']) {
    rsProc.train.anima_loop = mode === 'layer' ? { enabled: true } :
      { enabled: true, mode, first_block: 0, last_block: 3, passes: 4 };
    for (const value of ['fold', 'route']) {
      assert.equal(foldOption(value).disabled, false);
      foldSelect().onChange({ target: { value } });
      assert.equal(skipWarning(), false);
      assert.equal(acceleration.animaOptimizationError(rsProc), null);
      assert.equal(animaLoop.animaLoopError(rsProc), null);
      assert.ok(rsText('RS 4/4 선택'));
      assert.ok(rsText(mode === 'layer' ? '1/16 토큰 26회' : '전체 토큰 10회'));
      assert.ok(rsText(value === 'fold' ? '축소·복원 경계' : '동일한 토큰 위치'));
      assert.ok(rsText('각 블록의 토큰 수와 반복 횟수'));
      const serialized = migrateJobConfig(clone(savedJob)).config.process[0];
      assert.equal(serialized.train.anima_loop.enabled, true);
      assert.equal(serialized.train.anima_optimizations.fold_mode, value);
      assert.equal(serialized.train.anima_optimizations.fold_dense_tail, 11);
      assert.equal(serialized.train.anima_optimizations.rs_reserve_mib, 3072);
      for (const key of ['rs_memory', 'rs_replay', 'rs_lora', 'rs_norm']) {
        assert.equal(serialized.train.anima_optimizations[key], true);
      }
      rsInput('fold_direct').onChange({ target: { checked: true } });
      assert.ok(rsText('셀프 어텐션 재사용을 건너뜁니다'));
      rsInput('fold_direct').onChange({ target: { checked: false } });
      const beforeDepth = clone(rsProc.train.anima_loop);
      Object.assign(rsProc.train.anima_loop, { passes: 4, random_depth: true, min_passes: 1, backprop_passes: 2 });
      assert.equal(animaLoop.animaLoopError(rsProc), null);
      assert.equal(acceleration.animaOptimizationError(rsProc), null);
      assert.ok(rsText('RS 4/4 선택') && rsText('마지막 최대 2회'));
      assert.ok(rsText(mode === 'layer' ? '1/16 토큰 18~42회' : '전체 토큰 4~10회'));
      Object.assign(rsProc.train.anima_loop, { input_injection: true, deep_supervision: true });
      assert.equal(animaLoop.animaLoopError(rsProc), null);
      assert.equal(acceleration.animaOptimizationError(rsProc), null);
      assert.ok(rsText('RS 4/4 선택') && rsText('중간 예측 최대 1개'));
      const reload = migrateJobConfig(YAML.parse(YAML.stringify(savedJob))).config.process[0];
      assert.deepEqual(clone(reload.train.anima_loop), clone(rsProc.train.anima_loop));
      assert.equal(reload.train.anima_optimizations.fold_mode, value);
      assert.equal(reload.train.anima_optimizations.rs_replay, true);
      rsProc.train.anima_loop = beforeDepth;
      loopForm().props.onToggle(false);
      assert.equal(foldSelect().value, value);
      loopForm().props.onToggle(true);
      assert.equal(foldSelect().value, value);
    }
  }
}
Object.assign(rsProc, beforeCombined);
console.log('Anima Fold/Route + Loop + all RS settings, 6 adapter layouts and serialization passed');
const depthPath = path.join(__dirname, '../config/examples/train_topklora_anima_loop_depth_rs_vast.yaml');
const depthProc = migrateJobConfig(YAML.parse(fs.readFileSync(depthPath, 'utf8'))).config.process[0];
assert.equal(animaLoop.animaLoopError(depthProc), null);
assert.equal(acceleration.animaOptimizationError(depthProc), null);
assert.equal(topk.topkError(depthProc), null);
assert.equal(animaLoop.loopProfile(depthProc.train.anima_loop).total(28), '28~52');
assert.equal(depthProc.train.anima_loop.backprop_passes, 2);
console.log('Anima random depth + truncated backpropagation, presets, estimates and YAML round trips passed');
const examplePath = path.join(__dirname, '../config/examples/train_topklora_anima_fold_loop_rs_vast.yaml');
const exampleJob = migrateJobConfig(YAML.parse(fs.readFileSync(examplePath, 'utf8')));
const exampleProc = exampleJob.config.process[0];
assert.equal(acceleration.animaOptimizationError(exampleProc), null);
assert.equal(animaLoop.animaLoopError(exampleProc), null);
assert.equal(topk.topkError(exampleProc), null);
assert.deepEqual(clone(exampleProc.datasets[0].resolution), [768, 1024, 1536]);
const exampleFields = elements(AnimaOptimizations({
  processConfig: exampleProc, onChange: cfg => { exampleProc.train.anima_optimizations = clone(cfg); },
}));
const exampleMode = exampleFields.find(n => n.props?.name === 'fold_mode').props;
assert.equal(exampleMode.value, 'fold');
assert.ok(exampleFields.some(n => String(n.props?.children).includes('RS 4/4 선택')));
assert.ok(!exampleFields.some(n => String(n.props?.children).includes('RS 가속을 건너뜁니다')));
exampleMode.onChange({ target: { value: 'route' } });
const imported = migrateJobConfig(YAML.parse(YAML.stringify(exampleJob))).config.process[0];
assert.equal(imported.train.anima_loop.enabled, true);
assert.equal(imported.train.anima_optimizations.fold_mode, 'route');
assert.equal(imported.train.anima_optimizations.fold_dense_tail, 200);
assert.equal(imported.train.anima_optimizations.fold_direct, false);
assert.equal(acceleration.animaOptimizationError(imported), null);
console.log('Vast.ai mixed-resolution example import and route export passed');
for (const arch of ['krea2', 'moss_image']) {
  const file = path.join(__dirname, '../config/examples/train_topklora_' + arch + '_loop_rs_vast.yaml');
  const job = migrateJobConfig(YAML.parse(fs.readFileSync(file, 'utf8')));
  const proc = job.config.process[0];
  assert.equal(proc.model.arch, arch);
  assert.equal(topk.topkError(proc), null);
  assert.equal(animaLoop.animaLoopError(proc), null);
  assert.equal(acceleration.animaOptimizationError(proc), null);
  assert.deepEqual(clone(proc.datasets[0].resolution), [768, 1024, 1536]);
  assert.ok(proc.train.anima_loop.random_depth && proc.train.anima_loop.backprop_passes === 2);
  const form = AnimaOptimizations({ processConfig: proc, onChange: c => { proc.train.anima_optimizations = c; } });
  assert.ok(elements(form).some(n => String(n.props.children).includes('RS 4종 끄기')));
  assert.ok(!elements(form).some(n => String(n.props.children).includes('RS 가속은 건너뜁니다')));
  elements(form).find(n => n.props.name === 'fold_mode').props.onChange({ target: { value: 'route' } });
  const copy = migrateJobConfig(YAML.parse(YAML.stringify(job))).config.process[0];
  assert.equal(copy.train.anima_optimizations.fold_mode, 'route');
  assert.equal(topk.topkError(copy), null);
  assert.deepEqual(clone(copy.network), clone(proc.network));
}
console.log('Krea 2 and MOSS-Image Vast examples imported, changed to Route and reloaded');
for (const modify of [
  p => { p.train.train_unet = false; },
  p => { delete p.network; },
  p => { p.model.arch = 'anima:2.9b'; },
  p => { p.model.compile = true; p.model.block_compile = false; },
  p => { p.model.layer_offloading = true; p.model.layer_offloading_transformer_percent = 0.1; },
]) {
  const other = clone(rsProc);
  modify(other);
  assert.ok(acceleration.animaOptimizationError(other));
  other.train.anima_optimizations.enabled = false;
  assert.equal(acceleration.animaOptimizationError(other), null);
}
rsProc.train.train_duration_unit = 'epochs';
rsProc.train.steps = 1;
assert.equal(acceleration.animaOptimizationError(rsProc), null);
assert.ok(rsFields().some(el => String(el.props?.children).includes('에포크를 스텝으로')));
rsProc.train.train_duration_unit = 'steps';
foldSelect().onChange({ target: { value: 'off' } });
assert.equal(acceleration.animaOptimizationError(rsProc), null);
assert.equal(rsInput('fold_dense_tail'), undefined);
rsProc.model.arch = 'anima:2.9b';
assert.equal(foldSelect(), undefined);
const { handleModelArchChange } = loadModule('../ui/src/app/jobs/new/utils.ts', {
  '@/utils/animaLoop': animaLoop, '@/utils/basic': { objectCopy: clone }, '@/utils/decoderLoss': lpl,
});
foldProc.sample = { samples: [] };
const changed = {};
handleModelArchChange([{ name: 'anima' }, { name: 'anima:2.9b' }], 'anima', 'anima:2.9b', foldJob,
  (value, key) => { changed[key] = value; });
assert.equal(changed['config.process[0].train.anima_optimizations.fold_mode'], 'off');
handleModelArchChange([{ name: 'anima' }, { name: 'flux' }], 'anima', 'flux', foldJob,
  (value, key) => { changed[key] = value; });
for (const key of Object.keys(lpl.decoderLossDefaults)) {
  assert.ok(Object.hasOwn(changed, 'config.process[0].train.' + key));
  assert.equal(changed['config.process[0].train.' + key], undefined);
}
console.log('Anima Fold UI: legacy, enable, route, tail, validation, migration, arch switch and off passed');
let formDataset = clone(defaultDatasetConfig);
const train = clone(defaultJobConfig.config.process[0].train);
const render = () => CaptionSettings({ dataset: formDataset, train, onChange: value => { formDataset = clone(value); } });
const control = label => {
  const field = elements(render()).find(node => node.props?.label === label);
  assert.ok(field, `Missing GUI field: ${label}`);
  return field.props;
};
const maskLabel = 'Auto Mask Watermarks';
assert.ok(!elements(render()).some(node => node.props?.label === maskLabel));
control('Caption Format').onChange('moss_json');
assert.equal(control(maskLabel).checked, false);
control(maskLabel).onChange(true);
assert.equal(control(maskLabel).checked, true);
assert.equal(formDataset.caption_ext, 'json');
assert.equal(control('Caption Mode').options.some(option => option.value === 'tags_only'), true);
control('Dataset Trigger Word').onChange('my_character');
control('Short Weight').onChange(10);
control('Medium Weight').onChange(20);
control('Long Weight').onChange(70);
control('Caption Mode').onChange('tags_only');
assert.equal(formDataset.caption_mode, 'mixed');
assert.deepEqual(formDataset.mixed_weights, { tags: 1, nl: 0, tags_nl: 0, nl_tags: 0 });
control('Caption Mode').onChange('mixed');
control('Tags Weight').onChange(25);
control('Natural Language Weight').onChange(25);
control('Tags + Natural Language Weight').onChange(25);
control('Natural Language + Tags Weight').onChange(25);
const savedForm = migrate(formDataset);
assert.equal(savedForm.caption_format, 'moss_json');
assert.equal(savedForm.mask_watermarks, true);
assert.equal(savedForm.trigger_word, 'my_character');
assert.deepEqual(savedForm.caption_length_weights, { short: 10, medium: 20, long: 70 });
assert.deepEqual(savedForm.mixed_weights, { tags: 25, nl: 25, tags_nl: 25, nl_tags: 25 });
assert.deepEqual(migrate(clone(savedForm)), savedForm);
assert.equal(captionConfig.captionSettingsErrors(formDataset, train).length, 0);
for (const conflict of [
  { shuffle_caption: true }, { shuffle_tokens: true, shuffle_caption: undefined },
  { token_dropout_rate: .1 }, { random_triggers: ['tag'] },
]) {
  for (const datasetCache of [false, true]) {
    assert.ok(captionConfig.captionSettingsErrors(
      { ...formDataset, ...conflict, cache_text_embeddings: datasetCache },
      { ...train, cache_text_embeddings: !datasetCache },
    ).some(error => error.includes('Cache Text Embeddings')));
  }
}
for (const flag of ['short_and_long_captions', 'short_and_long_captions_encoder_split']) {
  assert.equal(captionConfig.captionSettingsErrors(formDataset, { ...train, [flag]: true }).length, 0);
  assert.ok(captionConfig.captionSettingsErrors(formDataset, {
    ...train, cache_text_embeddings: true, [flag]: true,
  }).some(error => error.includes('Short/long')));
}
for (const weights of [{ short: 0, medium: 0, long: 0 }, { short: -1 }, { short: Infinity }]) {
  assert.ok(captionConfig.captionSettingsErrors({ ...formDataset, caption_length_weights: weights }, train).length);
}
formDataset.caption_length_weights = { short: 0, medium: 0, long: 0 };
assert.ok(elements(render()).some(node => node.props?.role === 'alert'), 'Invalid settings must show a visible error');
// Leaving MOSS JSON must not keep reading annotation files as raw text prompts.
for (const ext of ['json', '.json', 'JSON']) {
  const back = captionConfig.setCaptionFormat({ ...formDataset, caption_ext: ext }, 'text');
  assert.equal(back.caption_ext, 'txt', `caption_ext ${ext} must reset to txt`);
}
assert.equal(captionConfig.setCaptionFormat({ ...formDataset, caption_ext: 'caption' }, 'text').caption_ext, 'caption');
const rawJsonText = { ...clone(defaultDatasetConfig), caption_ext: 'json' };
assert.equal(captionConfig.setCaptionFormat(rawJsonText, 'text').caption_ext, 'json', 'text + raw JSON stays as is');
control(maskLabel).onChange(false);
assert.equal(migrate(formDataset).mask_watermarks, false);
control('Caption Format').onChange('text');
assert.ok(!elements(render()).some(node => node.props?.label === maskLabel));
assert.equal(formDataset.caption_ext, 'txt');
console.log('MOSS JSON UI config: defaults, partial weights, and save/load round trips passed.');
console.log('MOSS JSON GUI: format, content modes, weights, trigger, and validation handlers passed.');

// Build-generated Next route validators expose unrelated existing API signature
// errors. Validate application sources independently of those generated files.
const uiRoot = path.resolve(__dirname, '../ui');
const config = ts.readConfigFile(path.join(uiRoot, 'tsconfig.json'), ts.sys.readFile);
if (config.error) throw new Error(ts.flattenDiagnosticMessageText(config.error.messageText, '\n'));
const parsed = ts.parseJsonConfigFileContent(config.config, ts.sys, uiRoot);
const sources = parsed.fileNames.filter(name => !name.replaceAll('\\', '/').includes('/.next/'));
const program = ts.createProgram(sources, { ...parsed.options, incremental: false });
const diagnostics = [...parsed.errors, ...ts.getPreEmitDiagnostics(program)];
if (diagnostics.length) {
  console.error(ts.formatDiagnosticsWithColorAndContext(diagnostics, {
    getCanonicalFileName: name => name,
    getCurrentDirectory: () => uiRoot,
    getNewLine: () => '\n',
  }));
  process.exit(1);
}
console.log('UI source TypeScript check passed (generated Next route validators excluded).');
