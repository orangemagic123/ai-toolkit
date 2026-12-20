"""Small training integration tests. No model weights or downloads required."""
import math
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch
from accelerate import Accelerator
from PIL import Image
from safetensors.torch import load_file, save_file

from toolkit.config_modules import DatasetConfig, TrainConfig, preprocess_dataset_raw_config
from toolkit.ema import ExponentialMovingAverage
from toolkit.optimizer import get_optimizer
from toolkit.scheduler import get_lr_scheduler
from toolkit.util.gradient_checkpointing import ResolutionCheckpointing, checkpoint_indices


@pytest.fixture
def trainer():
    # The dataloader initializes a global Accelerator on import.
    accelerator = Accelerator(cpu=True)
    from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
    process = SDTrainer.__new__(SDTrainer)
    process.accelerator = accelerator
    return process


@pytest.mark.parametrize("ratio", [0, 0.15, 1])
@pytest.mark.parametrize("kind", ["cosine", "cosine_with_warmup", "cosine_with_restarts"])
def test_cosine_groups_resume(kind, ratio):
    def make():
        opt = torch.optim.SGD([{"params": [torch.zeros(1)], "lr": lr} for lr in [1., 0.1]])
        kwargs = {"num_warmup_steps": 2} if kind == "cosine_with_warmup" else {}
        if kind == "cosine_with_restarts":
            kwargs["T_mult"] = 2
        return opt, get_lr_scheduler(kind, opt, total_iters=10, min_lr_ratio=ratio, **kwargs)

    opt, schedule = make()
    for step in range(11):
        if kind == "cosine_with_warmup":
            progress = (step - 2) / 8
        else:
            progress = step / 10
        if kind == "cosine_with_restarts" and step == 10:
            progress = 0
        factor = ratio + (1 - ratio) * (1 + math.cos(math.pi * progress)) / 2
        if progress < 0:
            factor = step / 2
        assert schedule.get_last_lr() == pytest.approx([factor, factor * 0.1])
        if step == 5:
            resumed_opt, resumed = make()
            resumed_opt.load_state_dict(opt.state_dict())
            resumed.load_state_dict(schedule.state_dict())
            opt, schedule = resumed_opt, resumed
        opt.step()
        schedule.step()
    if kind != "cosine_with_restarts" and ratio > 0:
        # Past total_iters, non-restarting cosine stays floored instead of bouncing back up.
        assert schedule.get_last_lr() == pytest.approx([ratio, ratio * 0.1])


def test_cosine_none_min_lr_ratio():
    opt = torch.optim.SGD([torch.zeros(1)], lr=0.1)
    sched = get_lr_scheduler("cosine_with_warmup", opt, total_iters=10, num_warmup_steps=2, min_lr_ratio=None)
    assert sched is not None


@pytest.mark.parametrize("kind", ["AdamW_Fused", "adamw"])
def test_fused_cpu_fallback_and_betas(kind, capsys):
    param = torch.nn.Parameter(torch.ones(1))
    options = {"fused": True, "eps": 1e-7, "betas": [0.9, 0.99]}
    opt = get_optimizer([{"params": iter([param])}], kind, optimizer_params=options)
    assert not opt.defaults["fused"] and opt.defaults["eps"] == 1e-7
    assert "standard AdamW" in capsys.readouterr().out
    assert options["fused"]
    assert opt.param_groups[0]["params"][0] is param
    for name in ("adafactor", "automagic", "automagic2", "automagic3"):
        opt = get_optimizer([torch.nn.Parameter(torch.ones(1))], name, optimizer_params={"betas": [0.9, 0.99]})
        assert "betas" not in opt.defaults


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_cuda_step():
    param = torch.nn.Parameter(torch.ones(2, device="cuda"))
    opt = get_optimizer(iter([param]), "adamw_fused", 0.01)
    assert opt.defaults["fused"]
    param.sum().backward()
    opt.step()
    assert (param < 1).all()


def test_checkpointing_live_blocks_and_reset():
    config = TrainConfig(gradient_checkpointing_by_resolution={"768": 0, 1536: 55})
    assert checkpoint_indices(10, 55) == {1, 3, 4, 6, 8, 9}
    control = ResolutionCheckpointing(config, [768, 1024, 1536])
    model = torch.nn.Module()
    model.transformer = torch.nn.Module()
    model.transformer.transformer_blocks = torch.nn.ModuleList(torch.nn.Identity() for _ in range(10))
    calls = []
    def original(fn, value):
        calls.append(fn)
        return fn(value)
    model.transformer._gradient_checkpointing_func = original
    control.install(model, lambda _: None)
    blocks = model.transformer.transformer_blocks
    blocks[0] = torch.compile(blocks[0], backend="eager")
    blocks[1] = torch.compile(blocks[1], backend="eager")
    for res, count in [(768, 0), (1536, 6), (1024, 10), (768, 0)]:
        calls.clear()
        with control.for_batch(NS(file_items=[NS(dataset_config=NS(resolution=res))])):
            for block in blocks:
                model.transformer._gradient_checkpointing_func(block, torch.ones(1))
        assert len(calls) == count
        if res == 1536:
            assert blocks[1] in calls and blocks[0] not in calls
    with pytest.raises(RuntimeError), control.for_batch(NS(latents=torch.empty(1, 4, 192, 192))):
        assert control.percent == 55
        raise RuntimeError()
    assert control.percent == 100


@pytest.mark.parametrize("n", [1, 2, 3])
def test_epochs_real_loader(tmp_path, n, trainer):
    from toolkit.data_loader import get_dataloader_from_datasets

    # One source repeated 295 times exercises the real bucket and loader code.
    Image.new("RGB", (64, 64)).save(tmp_path / "one.png")
    raw = [{"folder_path": str(tmp_path), "resolution": [768, 1024, 1536][:n],
            "num_workers": 0, "num_repeats": 295, "buckets": True}]
    trainer.datasets = [DatasetConfig(**ds) for ds in preprocess_dataset_raw_config(raw)]
    sd = NS(get_bucket_divisibility=lambda: 32, get_latent_space_version=lambda: "sd1",
            get_text_embedding_space_version=lambda: "sd1", model_config=NS(), vae=None,
            unet=None, adapter=None, use_raw_control_images=False, load_rgba=False, encode_control_in_text_embeddings=False, te_padding_side="right")
    trainer.data_loader = get_dataloader_from_datasets(trainer.datasets, 1, sd, total_epochs=99)
    trainer.data_loader_reg = None
    assert len(trainer.data_loader) == 295 * n
    trainer.raw_process_config = {"train": {}}
    trainer.train_config = TrainConfig(train_duration_unit="epochs", epochs=99)
    trainer.update_db_key = Mock()
    trainer.resolve_epoch_steps()
    assert trainer.train_config.steps == 29205
    assert trainer.train_config.steps / len(trainer.data_loader) == 99 / n
    trainer.update_db_key.assert_called_once_with("total_steps", 29205)
    sampler = trainer.data_loader.sampler
    if n == 2:
        for _ in range(10):
            order = list(sampler)
            assert sum(sampler.resolutions[i] == 768 for i in order[:295]) in (147, 148)
    trainer.data_loader = get_dataloader_from_datasets(trainer.datasets, 4, sd, pool_datasets=True, total_epochs=99)
    assert len(trainer.data_loader) == 74 * n
    if n == 2:
        sampler = trainer.data_loader.sampler
        for _ in range(10):
            order = list(sampler)
            assert sorted(order) == list(range(148))
            assert sum(sampler.resolutions[i] == 768 for i in order[:74]) == 37
    trainer.train_config.gradient_accumulation = 4
    trainer.resolve_epoch_steps()
    assert trainer.train_config.steps == 1832
    assert trainer._last_step_batches == 2


def test_epoch_regularization_and_legacy_accumulation(trainer):
    trainer.datasets = [NS(resolution=r) for r in (768, 768, 1024)]
    trainer.train_config = TrainConfig(train_duration_unit="epochs", epochs=3, gradient_accumulation_steps=3)
    trainer.raw_process_config = {"train": {}}
    trainer.save_config = NS(save_every=4)
    trainer.sample_config = NS(sample_every=6, sample_start_step=0)
    trainer.data_loader, trainer.data_loader_reg = range(7), range(2)
    trainer.resolve_epoch_steps()
    count = trainer.train_config.steps
    assert sum(not trainer.is_regularization_step(i) for i in range(count)) == 11
    assert not trainer.is_regularization_step(count - 1)
    assert trainer.get_scheduler_training_steps() == math.ceil(count / 3)


def test_best_ema_export_restore_and_retention(tmp_path, trainer):
    trainer.train_config = TrainConfig(validation_config={"save_best_validation": True})
    trainer.accelerator = NS(is_main_process=True)
    trainer.job = NS(name="example")
    trainer.save_root = str(tmp_path)
    trainer.save_config = NS(dtype="fp32", max_step_saves_to_keep=0)
    trainer.sd = NS(unet=torch.nn.Linear(1, 1))
    trainer.embedding = trainer.adapter = trainer.decorator = trainer.embed_config = None
    trainer.is_fine_tuning = trainer.named_lora = False
    trainer.meta, trainer.additional_logs, trainer._validation_cache = {}, {}, {}
    trainer.update_training_metadata = Mock()
    trainer.step_num, trainer.best_val_loss = 2, math.inf
    param = torch.nn.Parameter(torch.tensor([1.]))
    trainer.ema = ExponentialMovingAverage([param])
    with torch.no_grad():
        param.fill_(2)
    def export(path, **kwargs):
        save_file({"weight": param.detach()}, path, metadata=kwargs["metadata"])
    trainer.network = NS(multiplier=0.7, save_weights=export)
    trainer._validation_loss = Mock(side_effect=[0.3, 0.3, math.nan, math.inf, 0.4, 0.1, 0.05])
    trainer.validate()
    best = tmp_path / "example_best.safetensors"
    assert load_file(best)["weight"].item() == 1
    assert param.item() == 2 and trainer.network.multiplier == 0.7
    trainer.step_num = 3
    for _ in range(4):
        trainer.validate()
    assert trainer.best_val_step == 2
    trainer.validate()
    trainer.best_val_loss = math.inf
    trainer.restore_best_validation()
    assert trainer.best_val_loss == 0.1 and trainer.best_val_step == 3
    trainer.network.save_weights = Mock(side_effect=OSError("disk full"))
    with pytest.raises(OSError):
        trainer.validate()
    assert trainer.ema._is_train_mode and param.item() == 2 and trainer.network.multiplier == 0.7
    assert trainer.sd.unet.training and trainer.best_val_loss == 0.1
    assert trainer.get_latest_save_path(include_pretrained_lora=False) is None
    for i in range(3):
        (tmp_path / f"example_{i:09d}.safetensors").touch()
    trainer.clean_up_saves()
    assert len(list(tmp_path.glob("*.safetensors"))) == 4
    trainer.save_config.max_step_saves_to_keep = 1
    trainer.clean_up_saves()
    assert best.exists() and len(list(tmp_path.glob("*.safetensors"))) == 2


def test_ema_foreach_matches_original():
    params = [torch.nn.Parameter(torch.randn(12)) for _ in range(3)]
    ema = ExponentialMovingAverage(params, decay=0.93)
    with torch.no_grad():
        for p in params:
            p.add_(0.37)
    expected = [s - (s - p) * (1 - ema.decay) for s, p in zip(ema.shadow_params, params)]
    with patch.object(torch, "_foreach_lerp_", wraps=torch._foreach_lerp_) as lerp:
        ema.update()
        lerp.assert_called_once()
    for shadow, ref in zip(ema.shadow_params, expected):
        torch.testing.assert_close(shadow, ref)


@pytest.mark.parametrize("kind", ["adamw", "adafactor"])
@pytest.mark.parametrize("bad_grad", [True, False])
def test_nonfinite_window_skips_update(kind, bad_grad, trainer):
    trainer.train_config = TrainConfig(optimizer=kind)
    param = torch.nn.Parameter(torch.ones(2))
    trainer.optimizer = trainer.accelerator.prepare(get_optimizer([param], kind))
    trainer.timer = lambda _: nullcontext()
    trainer.sd = NS(is_multistage=False)
    trainer.adapter = trainer.embedding = None
    trainer.ema, trainer.lr_scheduler = Mock(), Mock()
    trainer._accumulated_samples = trainer._accumulation_microsteps = trainer.steps_this_boundary = 0
    trainer.is_grad_accumulation_step = True
    trainer.end_of_training_loop = Mock()
    trainer.train_single_accumulation = Mock(side_effect=[torch.tensor(1. if bad_grad else math.nan), torch.tensor(1.)])
    param.grad = torch.ones_like(param)
    batch = NS(file_items=[1])
    trainer.hook_train_loop(batch)
    trainer.is_grad_accumulation_step = False
    param.grad = torch.full_like(param, math.inf if bad_grad else 1.)
    trainer.hook_train_loop(batch)
    assert param.grad is None and torch.equal(param, torch.ones(2))
    trainer.ema.update.assert_not_called()
    trainer.lr_scheduler.step.assert_not_called()


def test_cosmos_checkpointed_backward():
    from toolkit.models.v2.diffusion_models.cosmos import CosmosTransformer3DModel

    model = CosmosTransformer3DModel(
        in_channels=4, out_channels=4, num_attention_heads=1, attention_head_dim=32,
        num_layers=2, text_embed_dim=16, adaln_lora_dim=8, max_size=(2, 8, 8),
        concat_padding_mask=False, extra_pos_embed_type=None,
    )
    model.enable_gradient_checkpointing()
    original = Mock(wraps=model._gradient_checkpointing_func)
    model._gradient_checkpointing_func = original
    control = ResolutionCheckpointing(TrainConfig(gradient_checkpointing_percent=50), [1024])
    control.install(model, lambda _: None)
    blocks = model.transformer_blocks
    blocks[1] = torch.compile(blocks[1], backend="eager")
    with control.for_batch(NS(file_items=[])):
        output = model(hidden_states=torch.randn(1, 4, 1, 8, 8), timestep=torch.tensor([0.4]),
                       encoder_hidden_states=torch.randn(1, 3, 16)).sample
        output.square().mean().backward()
    assert original.call_count == 1 and original.call_args.args[0] is blocks[1]
    assert all(next(block.parameters()).grad is not None for block in blocks)


@pytest.mark.parametrize("prefix", [0, 10])
def test_epoch_resume_keeps_remaining_order_and_schedule(tmp_path, trainer, prefix):
    from toolkit.data_loader import ResolutionSplitSampler
    from toolkit.util.training_state import load_training_state

    items = [NS(dataset_config=NS(resolution=r)) for r in [768, 1024] * 10]
    datasets = [NS(file_list=items, dataset_config=NS(buckets=False))]
    sampler = ResolutionSplitSampler(datasets, torch.utils.data.RandomSampler(items), prefix)
    order = list(sampler)
    trainer.data_loader = NS(sampler=sampler)
    trainer.train_config = TrainConfig(train_duration_unit="epochs", epochs=3, steps=30)
    trainer.optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.01)
    trainer.lr_scheduler = get_lr_scheduler("cosine", trainer.optimizer, total_iters=30)
    trainer.network = trainer.ema = None
    trainer._completed_steps = trainer._epoch_batches_seen = 7
    trainer._accumulated_samples = trainer._accumulation_microsteps = trainer.epoch_num = 0
    checkpoint = tmp_path / "weights.safetensors"
    checkpoint.write_bytes(b"checkpoint")
    trainer._save_model = Mock(return_value=[str(checkpoint)])
    trainer.clean_up_saves = Mock()
    trainer.save()
    state = load_training_state(checkpoint)
    progress = state["progress"]
    resumed = ResolutionSplitSampler(datasets, torch.utils.data.RandomSampler(items), prefix)
    resumed.resume(progress["epoch_order"], progress["epoch_batches_seen"])
    assert list(resumed) == order[7:]
    assert len(resumed) == 20 and sorted(resumed) == list(range(20))
    assert trainer.restore_scheduler_state(state, trainer.optimizer)
    trainer.train_config.steps = 50
    trainer.lr_scheduler = get_lr_scheduler("cosine", trainer.optimizer, total_iters=50)
    assert not trainer.restore_scheduler_state(state, trainer.optimizer)
    assert trainer.lr_scheduler.T_max == 50
