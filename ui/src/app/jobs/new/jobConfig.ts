'use client';
import { isMac } from '@/helpers/basic';
import { defaultSampleConfig } from '@/helpers/defaultSamples';
import { JobConfig, SampleConfig, DatasetConfig, SliderConfig } from '@/types';

const defaultMixedCaptionWeights = {
  tags: 40,
  nl: 30,
  tags_nl: 20,
  nl_tags: 10,
};

export const defaultDatasetConfig: DatasetConfig = {
  folder_path: '/path/to/images/folder',
  mask_path: null,
  mask_min_value: 0.1,
  default_caption: '',
  caption_ext: 'txt',
  caption_format: 'text',
  mask_watermarks: false,
  trigger_word: null,
  caption_length_weights: { short: 1, medium: 1, long: 1 },
  caption_dropout_rate: 0.05,
  protected_caption_dropout_rate: 0,
  caption_mode: 'single',
  mixed_weights: { ...defaultMixedCaptionWeights },
  token_dropout_rate: 0,
  keep_tokens: 0,
  keep_tokens_separator: '',
  secondary_separator: '',
  shuffle_caption: false,
  cache_latents_to_disk: false,
  is_reg: false,
  network_weight: 1,
  resolution: [512, 768, 1024],
  controls: [],
  shrink_video_to_frames: true,
  num_frames: 1,
  flip_x: false,
  flip_y: false,
  num_repeats: 1,
};

export const defaultSliderConfig: SliderConfig = {
  guidance_strength: 3.0,
  anchor_strength: 1.0,
  positive_prompt: 'person who is happy',
  negative_prompt: 'person who is sad',
  target_class: 'person',
  anchor_class: '',
};

export const defaultCompileOptions = {
  block_compile: true,
};

export const defaultJobConfig: JobConfig = {
  job: 'extension',
  config: {
    name: 'my_first_lora_v1',
    process: [
      {
        type: 'diffusion_trainer',
        training_folder: 'output',
        sqlite_db_path: './aitk_db.db',
        device: 'cuda',
        trigger_word: null,
        performance_log_every: 10,
        network: {
          type: 'lora',
          use_dora: false,
          linear: 32,
          linear_alpha: 32,
          conv: 16,
          conv_alpha: 16,
          lokr_full_rank: true,
          lokr_factor: -1,
          transformer_only: true,
          network_kwargs: {
            ignore_if_contains: [],
            exclude_layer_groups: [],
          },
        },
        save: {
          dtype: 'bf16',
          save_every: 250,
          max_step_saves_to_keep: 4,
          save_format: 'diffusers',
          push_to_hub: false,
        },
        datasets: [defaultDatasetConfig],
        train: {
          batch_size: 1,
          bypass_guidance_embedding: true,
          steps: 3000,
          train_duration_unit: 'steps',
          epochs: null,
          gradient_accumulation: 1,
          train_unet: true,
          train_text_encoder: false,
          gradient_checkpointing: true,
          gradient_checkpointing_percent: 100,
          gradient_checkpointing_by_resolution: {},
          attention_backend: 'native',
          noise_scheduler: 'flowmatch',
          optimizer: 'adamw8bit',
          lr_scheduler: 'constant',
          lr_scheduler_params: {},
          timestep_type: 'sigmoid',
          content_or_style: 'balanced',
          optimizer_params: {
            weight_decay: 1e-4,
          },
          unload_text_encoder: false,
          cache_text_embeddings: false,
          lr: 0.0001,
          ema_config: {
            use_ema: false,
            ema_decay: 0.99,
          },
          skip_first_sample: false,
          force_first_sample: false,
          disable_sampling: false,
          dtype: 'bf16',
          diff_output_preservation: false,
          diff_output_preservation_multiplier: 1.0,
          diff_output_preservation_class: 'person',
          switch_boundary_every: 1,
          loss_type: 'mse',
        },
        logging: {
          log_every: 1,
          use_ui_logger: true,
          log_captions_every_n_steps: 0,
        },
        model: {
          name_or_path: 'ostris/Flex.1-alpha',
          quantize: true,
          qtype: 'qfloat8',
          quantize_te: true,
          qtype_te: 'qfloat8',
          arch: 'flex1',
          low_vram: false,
          model_kwargs: {},
          compile: false,
        },
        sample: defaultSampleConfig,
      },
    ],
  },
  meta: {
    name: '[name]',
    version: '1.0',
  },
};

export const migrateJobConfig = (jobConfig: JobConfig): JobConfig => {
  const network = jobConfig?.config?.process?.[0]?.network;
  if (network) {
    network.network_kwargs ??= {};
    network.network_kwargs.ignore_if_contains ??= [];
    network.network_kwargs.exclude_layer_groups ??= [];
    const legacyDora = network.type?.toLowerCase() === 'dora';
    if (legacyDora) {
      network.type = 'lora';
    }
    if (network.use_dora === undefined) {
      network.use_dora = network.weight_decompose ?? network.dora_wd ?? legacyDora;
    }
  }

  // upgrade prompt strings to samples
  if (
    jobConfig?.config?.process &&
    jobConfig.config.process[0]?.sample &&
    Array.isArray(jobConfig.config.process[0].sample.prompts) &&
    jobConfig.config.process[0].sample.prompts.length > 0
  ) {
    let newSamples = [];
    for (const prompt of jobConfig.config.process[0].sample.prompts) {
      newSamples.push({
        prompt: prompt,
      });
    }
    jobConfig.config.process[0].sample.samples = newSamples;
    delete jobConfig.config.process[0].sample.prompts;
  }

  // upgrade job from ui_trainer to diffusion_trainer
  if (jobConfig?.config?.process && jobConfig.config.process[0]?.type === 'ui_trainer') {
    jobConfig.config.process[0].type = 'diffusion_trainer';
  }

  if ('auto_memory' in jobConfig.config.process[0].model) {
    jobConfig.config.process[0].model.layer_offloading = (jobConfig.config.process[0].model.auto_memory ||
      false) as boolean;
    delete jobConfig.config.process[0].model.auto_memory;
  }

  const processConfig = jobConfig.config.process[0];
  if (
    !processConfig.logging ||
    typeof processConfig.logging !== 'object' ||
    Array.isArray(processConfig.logging)
  ) {
    processConfig.logging = {
      log_every: 1,
      use_ui_logger: true,
      log_captions_every_n_steps: 0,
    };
  }
  if (processConfig.logging.log_captions_every_n_steps == null) {
    processConfig.logging.log_captions_every_n_steps = 0;
  }

  for (const dataset of processConfig.datasets ?? []) {
    if (!Array.isArray(dataset.resolution)) dataset.resolution = [dataset.resolution ?? 512];
    dataset.caption_format ??= 'text';
    dataset.mask_watermarks ??= false;
    dataset.caption_ext ??= dataset.caption_format === 'moss_json' ? 'json' : 'txt';
    const lengthWeights = dataset.caption_length_weights;
    dataset.caption_length_weights = lengthWeights
      ? { short: lengthWeights.short ?? 0, medium: lengthWeights.medium ?? 0, long: lengthWeights.long ?? 0 }
      : { short: 1, medium: 1, long: 1 };
    const existingWeights =
      dataset.mixed_weights && typeof dataset.mixed_weights === 'object' && !Array.isArray(dataset.mixed_weights)
        ? dataset.mixed_weights
        : {};
    dataset.mixed_weights = {
      ...(dataset.caption_format === 'moss_json' && dataset.mixed_weights
        ? { tags: 0, nl: 0, tags_nl: 0, nl_tags: 0 }
        : defaultMixedCaptionWeights),
      ...existingWeights,
    };
  }

  const trainConfig = jobConfig.config.process[0].train;
  trainConfig.steps ??= 1000;
  trainConfig.optimizer_params ??= { weight_decay: 0 };
  if (!trainConfig.lr_scheduler) {
    trainConfig.lr_scheduler = 'constant';
  }
  if (!trainConfig.lr_scheduler_params) {
    trainConfig.lr_scheduler_params = {};
  }

  if (isMac()) {
    jobConfig.config.process[0].device = 'mps';
  }

  return jobConfig;
};
