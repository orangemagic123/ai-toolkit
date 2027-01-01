import { useState } from 'react';
import { Checkbox, FormGroup, TextInput } from '@/components/formInputs';
import type { NetworkConfig } from '@/types';

const groups = [
  ['adaln', 'AdaLN / Modulation'],
  ['self_attn', 'Self-Attention'],
  ['cross_attn', 'Cross-Attention'],
  ['mlp', 'MLP / Feed-Forward'],
  ['io_embedders', 'Embedders & Output'],
] as const;

const parseLayers = (text: string) => text.split(',').map(layer => layer.trim()).filter(Boolean);

type Props = {
  network?: NetworkConfig | null;
  joint?: boolean;
  setJobConfig: (value: string[], key: string) => void;
};

export default function LayerExclusions({ network, setJobConfig, joint }: Props) {
  const excluded = network?.network_kwargs?.exclude_layer_groups ?? [];
  const custom = network?.network_kwargs?.ignore_if_contains ?? [];
  // Preserve trailing commas and spaces while typing, but save only actual names.
  const [draft, setDraft] = useState('');
  const text = parseLayers(draft).join(',') === custom.join(',') ? draft : custom.join(', ');

  return (
    <FormGroup label="Exclude Layers" className="border-t border-gray-700 pt-3">
      {groups.filter(([id]) => !joint || id !== 'cross_attn').map(([id, label]) => (
        <Checkbox
          key={id}
          label={joint && id === 'self_attn' ? 'Joint Attention' : label}
          checked={excluded.includes(id)}
          onChange={checked => {
            const next = checked ? [...excluded, id] : excluded.filter(group => group !== id);
            setJobConfig(next, 'config.process[0].network.network_kwargs.exclude_layer_groups');
          }}
        />
      ))}
      {(network?.transformer_only ?? true) && (
        <p className="text-xs text-gray-400">Transformer Only already skips embedders and outputs outside the blocks.</p>
      )}
      <details className="pt-1">
        <summary className="cursor-pointer text-sm text-gray-300 hover:text-white">
          Advanced: Custom Exclusions
          {custom.length > 0 && (
            <span className="ml-2 rounded-full bg-gray-700 px-2 py-0.5 text-xs">{custom.length}</span>
          )}
        </summary>
        <div className="mt-3 space-y-1">
          <TextInput
            label="Target Excluded Layers (Custom)"
            value={text}
            onChange={value => {
              setDraft(value);
              setJobConfig(parseLayers(value), 'config.process[0].network.network_kwargs.ignore_if_contains');
            }}
            placeholder="attn1.to_q, cross_attn.k_proj"
          />
          <p className="text-xs text-gray-400">
            Enter comma-separated, case-sensitive parts of Diffusers layer names or their ComfyUI names where supported.
          </p>
        </div>
      </details>
    </FormGroup>
  );
}
