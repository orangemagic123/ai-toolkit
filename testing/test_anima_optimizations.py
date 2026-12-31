"""Regression tests for Anima training, using small local Diffusers modules."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from diffusers.models.transformers.transformer_cosmos import CosmosTransformerBlock
from diffusers import AnimaTextConditioner

from extensions_built_in.diffusion_models.anima.anima import AnimaModel, AnimaPromptEmbeds
from extensions_built_in.diffusion_models.anima.conditioning_cache import AnimaConditionWriter
from extensions_built_in.diffusion_models.anima.optimizations import install, mark_sequence
from toolkit.anima_options import AnimaOptions
from toolkit.prompt_utils import PromptEmbeds, concat_prompt_embeds
from toolkit.util.cache_identity import encoder_cache_identity
from scripts.benchmark_anima_training import Adapters
from testing.test_moss_json_captions import FakeDataset, GET_SINGLE_ITEM, JsonItem, write_caption
from testing.test_protected_caption_dropout import NAMESPACE, DATASET_CONFIG
from toolkit.caption_utils import select_mixed_caption_selection
from toolkit.topk_lora import TopKConfig, topk_features
from extensions_built_in.diffusion_models.anima.compiled_topk import ScheduledTopK


def settings(**kwargs):
    return AnimaOptions.parse(dict(enabled=True, **kwargs))


def inputs():
    return (NS(arch="anima", layer_offloading=False, low_vram=False, quantize=False,
               compile=False, block_compile=True, model_kwargs={}),
            NS(train_text_encoder=False, short_and_long_captions=False,
               short_and_long_captions_encoder_split=False, xformers=False,
               attention_backend="native", cache_text_embeddings=False))


class AnimaOptimizationTest(unittest.TestCase):
    def test_scheduler_reuses_exact_indices_and_rejects_stale_tensors(self):
        scheduler = AnimaModel.get_train_scheduler()
        scheduler.set_train_timesteps(1000, device="cpu", timestep_type="weighted")
        indices = torch.tensor([0, 21, 999, 21])
        ts = scheduler.gather_training_timesteps(indices)
        self.assertIs(scheduler._training_indices(ts), indices)
        self.assertIsNone(scheduler._training_indices(ts.clone()))
        for cfg in (dict(timestep_type="weighted"), dict(timestep_type="weighted", x0_pred=True),
                    dict(v2=True), dict(v2=False)):
            actual = scheduler.get_weights_for_timesteps(ts, **cfg)
            expected = scheduler.get_weights_for_timesteps(ts.clone(), **cfg)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(scheduler.get_sigmas(ts, 4, torch.bfloat16, "cpu"),
                                   scheduler.get_sigmas(ts.clone(), 4, torch.bfloat16, "cpu"))
        ts[0] = ts[1]
        self.assertIsNone(scheduler._training_indices(ts))
        ts = scheduler.gather_training_timesteps(indices)
        indices.add_(0)
        self.assertIsNone(scheduler._training_indices(ts))
        ts = scheduler.gather_training_timesteps(indices)
        scheduler.timesteps = scheduler.timesteps.clone()
        self.assertIsNone(scheduler._training_indices(ts))

    def test_topk_schedule_no_recompiles_and_exact_ties(self):
        for policy in ("ste", "hard"):
            graphs = []
            def backend(graph, example_inputs):
                graphs.append(graph)
                return graph.forward
            opt = TopKConfig.parse(dict(rank=8, k_start=8, k=1, gradient=policy))
            schedule = ScheduledTopK(8, "cpu")
            def forward(x):
                return schedule(x, opt, True)
            compiled = torch.compile(forward, backend=backend, fullgraph=True)
            x = torch.tensor([[2., -1., 0., 2., 2., .5, 2., -.1]], requires_grad=True)
            for k in (8, 6, 3, 1):
                schedule.update(k)
                y = compiled(x)
                expected = topk_features(x, k, opt, training=True)
                torch.testing.assert_close(y, expected, rtol=0, atol=0)
                torch.testing.assert_close(torch.autograd.grad(y.sum(), x), torch.autograd.grad(expected.sum(), x))
            self.assertEqual(len(graphs), 1)

    def test_opt_in_and_validation(self):
        for values in ({"enabled": "false"}, {"bad": False}, {"attention": "oops"},
                       {"cache_batch_size": 0}, {"cache_batch_size": 33}, {"cache_batch_size": True},
                       {"caption_variants": True}, {"caption_variants": 0}, {"caption_variants": 33}):
            with self.assertRaises(ValueError):
                AnimaOptions.parse(values)
        model, train = inputs()
        opt = settings(cache_conditioning=True)
        opt.configure(model, train, object())
        self.assertTrue(train.cache_text_embeddings)
        for model.arch, train.train_text_encoder, model.model_kwargs in (
            ('flux', False, {}), ('anima', True, {}), ('anima', False, {'train_text_conditioner': True})
        ):
            with self.assertRaises(ValueError):
                opt.configure(model, train, object())
            AnimaOptions.parse(None).configure(model, train, None)

    def test_moss_variants_and_preservation(self):
        cfg = dict(caption_format="moss_json", cache_text_embeddings=True, caption_mode="mixed",
                   shuffle_caption=True, token_dropout_rate=.25, diff_output_preservation=True,
                   diff_output_preservation_class="woman")
        settings(cache_conditioning=True).prepare_dataset(cfg)
        del cfg["caption_format"]
        with tempfile.TemporaryDirectory() as folder:
            item = JsonItem(write_caption(folder), **cfg)
            item.trigger_word = "mychar"
            dataset = FakeDataset([item], item.dataset_config)
            dataset.caption_dict = dataset.transform = None
            dataset.cache_text_embeddings()
            self.assertGreater(len(dataset.encoded), 20)
            self.assertLessEqual(len(dataset.encoded), 80)
            for _ in range(80):
                loaded = GET_SINGLE_ITEM(dataset, 0)
                self.assertEqual(loaded.prompt_embeds.caption, loaded.caption)
                self.assertTrue(loaded.caption.startswith("mychar, portrait"))
                self.assertEqual(loaded.dop_prompt_embeds.caption, loaded.caption.replace("mychar", "woman"))
            dataset.encoded.clear()
            dataset.cache_text_embeddings()
            self.assertFalse(dataset.encoded)

    def test_final_condition_cache(self):
        model, _ = inputs()
        tc = AnimaTextConditioner(source_dim=16, target_dim=16, model_dim=16, num_layers=1,
                                  num_attention_heads=2, target_vocab_size=32,
                                  min_sequence_length=12).eval().requires_grad_(False)
        class Stub:
            trainable_model = NS(text_conditioner=tc, transformer=NS(dtype=torch.float32))
            device_torch = torch.device('cpu')
            torch_dtype = torch.float32
            train_text_conditioner = False
            max_sequence_length = 12
            model_config = model
            anima_options = settings(cache_conditioning=True)
            cache_conditioning = AnimaModel.cache_conditioning
            _condition_prompt_embeds = AnimaModel._condition_prompt_embeds
            encode_prompt_for_cache = AnimaModel.encode_prompt_for_cache

            def encode_prompt(self, length):
                return AnimaPromptEmbeds(torch.randn(1, 6, 16), torch.arange(length)[None],
                                         torch.ones(1, 6), torch.ones(1, length))
        sd = Stub()
        rows = [sd.encode_prompt_for_cache(n) for n in (3, 7)]
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "row.safetensors")
            rows[0].save(path)
            rows[0] = PromptEmbeds.load(path)
        self.assertEqual(rows[0].conditioned.shape, (1, 3, 16))
        self.assertEqual(rows[0].expand_to_batch(2).conditioned.shape[0], 2)
        batch = concat_prompt_embeds(rows).clone().detach().to("cpu")
        key = encoder_cache_identity(sd, "text")
        sd.anima_options = None
        self.assertNotEqual(key, encoder_cache_identity(sd, "text"))
        expected = sd._condition_prompt_embeds(batch)
        sd.anima_options = settings(cache_conditioning=True)
        with unittest.mock.patch.object(tc, "forward", side_effect=AssertionError("live adapter")):
            torch.testing.assert_close(sd._condition_prompt_embeds(batch), expected, rtol=1e-4, atol=1e-5)
        raw = sd.encode_prompt(2)
        self.assertIsNone(concat_prompt_embeds([rows[0], raw]).conditioned)
        tc.requires_grad_(True)
        with self.assertRaises(ValueError):
            sd.encode_prompt_for_cache(2)

    def test_batched_cache_padding_final_tail_and_memory_fallback(self):
        model, _ = inputs()
        tokenizer = NS(padding_side="right")
        calls = []
        def encode(captions):
            captions = captions if isinstance(captions, list) else [captions]
            calls.append(captions)
            if len(captions) > 2:
                raise torch.cuda.OutOfMemoryError("test")
            lengths = torch.tensor([max(1, len(c)) for c in captions])
            q = (torch.arange(lengths.max())[None, :] < lengths[:, None]).long()
            t = (torch.arange(lengths.max() + 1)[None, :] <= lengths[:, None]).long()
            return AnimaPromptEmbeds(q.float().unsqueeze(-1), t * 7, q, t, t.float().unsqueeze(-1))

        sd = NS(model_config=model, pipeline=NS(tokenizer=tokenizer), t5_tokenizer=tokenizer,
                anima_options=settings(cache_conditioning=True, cache_batch_size=4),
                print_and_status_update=lambda msg: None, encode_prompt_for_cache=encode)
        writer = AnimaConditionWriter(sd)
        with tempfile.TemporaryDirectory() as folder:
            rows = [(str(Path(folder) / f"{i}.safetensors"), cap)
                    for i, cap in enumerate(["a", "bbb", "gggg", "cc", "", "d", "d", "", "ee"])]
            writer.add(rows[:3])
            self.assertFalse(calls)
            writer.add(rows[3:])
            writer.flush()
            self.assertEqual(writer.limit, 2)
            self.assertEqual(calls, [["a", "bbb", "gggg", "cc"], ["a", "bbb"], ["gggg", "cc"],
                                     [""], ["d"], ["ee"]])
            self.assertFalse(writer.pending)
            for path, cap in rows:
                stored = PromptEmbeds.load(path)
                reference = encode(cap)
                for field in ("text_embeds", "t5_input_ids", "attention_mask", "t5_attention_mask", "conditioned"):
                    torch.testing.assert_close(getattr(stored, field), getattr(reference, field))
        tokenizer.padding_side = "left"
        self.assertEqual(AnimaConditionWriter(sd).limit, 1)

    def test_mixed_txt_and_random_triggers(self):
        cfg = dict(caption_mode="mixed", cache_text_embeddings=True,
                   random_triggers=["warm", "cold"], shuffle_caption=True)
        settings(cache_conditioning=True).prepare_dataset(cfg)
        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch.dict(
            NAMESPACE, select_mixed_caption_selection=select_mixed_caption_selection
        ):
            path = Path(folder) / "test.png"
            path.with_suffix(".txt").write_text("red, green, blue", encoding="utf-8")
            path.with_name("test_nl.txt").write_text("One, two, three.", encoding="utf-8")
            item = JsonItem(path)
            item.dataset_config = DATASET_CONFIG(**cfg)
            dataset = FakeDataset([item], item.dataset_config)
            dataset.caption_dict = dataset.transform = None
            dataset.cache_text_embeddings()
            self.assertGreaterEqual(len(dataset.encoded), 4)
            for _ in range(100):
                loaded = GET_SINGLE_ITEM(dataset, 0)
                self.assertEqual(loaded.prompt_embeds.caption, loaded.caption)
                self.assertTrue("cold" in loaded.caption or "warm" in loaded.caption)
                if loaded.mixed_caption_selection.includes_nl:
                    self.assertIn("One, two, three.", loaded.caption)

    def test_unsupported_modes_keep_original_processors(self):
        model, train = inputs()
        for cfg, attr, value in [(model, "quantize", True), (model, "layer_offloading", True),
                                 (train, "attention_backend", "flash"), (model, "low_vram", True)]:
            old = getattr(cfg, attr)
            setattr(cfg, attr, value)
            install(nn.Module(), settings(), model, train, None, lambda s: None)
            setattr(cfg, attr, old)

    def test_block_values_gradients_checkpointing_and_state(self):
        for kind in ("lora", "lokr", "lokr_dora"):
            torch.manual_seed(43)
            model, train = inputs()
            layer = CosmosTransformerBlock(2, 16, 16, mlp_ratio=2, adaln_lora_dim=16).requires_grad_(False)
            net = Adapters(layer, kind, "cpu")
            net.torch_multiplier.fill_(.75)
            root = nn.Module()
            root.transformer_blocks = nn.ModuleList([layer])
            root.forward = lambda *args: root.transformer_blocks[0](*args)
            x = torch.randn(1, 9, 32, requires_grad=True)
            pos = torch.randn(9, 16)
            args = (x, torch.randn(1, 6, 16), torch.randn(1, 32), torch.randn(1, 96), (pos.cos(), pos.sin()))
            parameters = [x, *net.unet_loras.parameters()]
            def run(fn):
                y = fn(*args)
                return (y, *torch.autograd.grad(y.square().mean(), parameters))
            expected = run(root)
            before = copy.deepcopy(root.state_dict())
            keys = list(net.unet_loras.state_dict())
            install(root, settings(), model, train, net, lambda s: None)
            self.assertEqual(layer.attn1.processor.pack is None, kind == "lokr_dora")
            if kind == "lokr_dora":
                self.assertTrue(all(m._anima_full_dora for m in net.unet_loras))
            for actual in (run(root), run(lambda *a: checkpoint(root, *a, use_reentrant=False))):
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got, want, atol=3e-6, rtol=1e-4)
            self.assertEqual(keys, list(net.unet_loras.state_dict()))
            torch.testing.assert_close(root.state_dict(), before)
            net.is_active = False
            with torch.no_grad():
                layer.attn1.to_q.weight.add_(.04)
                reference = root(*args)
            torch.testing.assert_close(root(*args), reference, atol=3e-6, rtol=1e-4)

    def test_image_length_marks(self):
        x = torch.zeros(1, 16, 32)
        pos = torch.ones(16, 16)
        mark_sequence(None, (x, None, None, None, (pos, pos.clone())))
        self.assertEqual(x._dynamo_weak_dynamic_indices, {1})
        self.assertEqual(pos._dynamo_weak_dynamic_indices, {0})


if __name__ == "__main__":
    unittest.main()
