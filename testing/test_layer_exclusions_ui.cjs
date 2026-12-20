// Run with node testing/test_layer_exclusions_ui.cjs after installing the UI dependencies.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('../ui/node_modules/typescript');

let draft = '';
const dependencies = {
  react: { useState: () => [draft, value => { draft = value; }] },
  'react/jsx-runtime': require('../ui/node_modules/react/jsx-runtime'),
  '@/helpers/basic': { isMac: () => false },
  '@/helpers/defaultSamples': { defaultSampleConfig: {} },
  '@/components/formInputs': { Checkbox: 'checkbox', FormGroup: 'group', TextInput: 'text' },
};

function load(file) {
  const source = fs.readFileSync(path.join(__dirname, '../ui/src', file), 'utf8');
  const compiled = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020, jsx: ts.JsxEmit.ReactJSX },
  });
  const exports = {};
  vm.runInNewContext(compiled.outputText, { exports, require: name => dependencies[name] });
  return exports;
}

const { defaultJobConfig, migrateJobConfig } = load('app/jobs/new/jobConfig.ts');
const LayerExclusions = load('app/jobs/new/LayerExclusions.tsx').default;
const { setNestedValue } = load('utils/hooks.tsx');
const clone = obj => JSON.parse(JSON.stringify(obj));
let job = clone(defaultJobConfig);
const network = () => job.config.process[0].network;
const kwargs = () => network().network_kwargs;
assert.deepEqual(kwargs().exclude_layer_groups, []);
delete network().network_kwargs;
delete network().linear_alpha;
job = clone(migrateJobConfig(job));
assert.deepEqual(kwargs(), { ignore_if_contains: [], exclude_layer_groups: [] });
assert.equal(network().linear_alpha, undefined);
network().network_kwargs = { ignore_if_contains: ['adaln', 'final_layer'], parameter_threshold: 100 };
job = clone(migrateJobConfig(job));

function elements(tree) {
  if (Array.isArray(tree)) return tree.flatMap(elements);
  if (!tree || !tree.props) return [];
  return [tree, ...elements(tree.props.children)];
}
const render = () => elements(LayerExclusions({
  network: network(),
  setJobConfig: (value, key) => { job = setNestedValue(job, value, key); },
}));
const find = type => render().find(node => node.type === type).props;
const controls = () => render().filter(node => node.type === 'checkbox').map(node => node.props);
assert.equal(find('group').label, 'Exclude Layers');
assert.equal(find('details').open, undefined);
assert.equal(find('span').children, 2);
assert.equal(find('text').value, 'adaln, final_layer');
assert.equal(find('text').label, 'Target Excluded Layers (Custom)');
assert.deepEqual(controls().map(c => c.label), [
  'AdaLN / Modulation', 'Self-Attention', 'Cross-Attention', 'MLP / Feed-Forward', 'Embedders & Output',
]);
const ids = ['adaln', 'self_attn', 'cross_attn', 'mlp', 'io_embedders'];
for (let i = 0; i < ids.length; i++) {
  assert.equal(controls()[i].checked, false);
  controls()[i].onChange(true);
  assert.equal(controls()[i].checked, true);
  assert.deepEqual(clone(kwargs().exclude_layer_groups), ids.slice(0, i + 1));
}
assert.deepEqual(clone(kwargs().ignore_if_contains), ['adaln', 'final_layer']);
controls()[2].onChange(false);
find('text').onChange(' attn1.to_q, , cross_attn.k_proj, ');
assert.equal(find('text').value, ' attn1.to_q, , cross_attn.k_proj, ');
job = clone(migrateJobConfig(clone(job)));
assert.deepEqual(kwargs(), {
  ignore_if_contains: ['attn1.to_q', 'cross_attn.k_proj'],
  parameter_threshold: 100,
  exclude_layer_groups: ids.filter(id => id !== 'cross_attn'),
});
const hint = () => render().some(node => node.type === 'p' && node.props.children.includes('Transformer Only'));
assert.ok(hint());
network().transformer_only = false;
assert.ok(!hint());
find('text').onChange('');
assert.ok(!render().some(node => node.type === 'span'));
delete network().network_kwargs;
controls()[0].onChange(true);
assert.deepEqual(clone(kwargs().exclude_layer_groups), ['adaln']);
console.log('Target exclusions: five switches, legacy jobs, custom input, badge, hint and clone round trip passed.');
