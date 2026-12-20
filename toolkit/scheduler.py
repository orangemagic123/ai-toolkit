import math
import torch
from typing import Optional
from diffusers.optimization import (
    SchedulerType,
    TYPE_TO_SCHEDULER_FUNCTION,
    get_constant_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
)


def get_lr_scheduler(
        name: Optional[str],
        optimizer: torch.optim.Optimizer,
        **kwargs,
):
    raw_ratio = kwargs.pop("min_lr_ratio", None)
    ratio = max(0.0, min(1.0, 0.0 if raw_ratio is None else float(raw_ratio)))
    if ratio and name in ("cosine", "cosine_with_warmup", "cosine_with_restarts"):
        # Preserve native schedulers (and their old state dicts) for the zero floor.
        total = kwargs.pop("total_iters", None)
        warmup, cycles, multiplier = 0, 0.5, 1
        if name == "cosine_with_warmup":
            total = kwargs.pop("num_training_steps", None) or total
            warmup = kwargs.pop("num_warmup_steps", 1000)
            cycles = kwargs.pop("num_cycles", 0.5)
        elif name == "cosine_with_restarts":
            total = kwargs.pop("T_0", total)
            multiplier = kwargs.pop("T_mult", 1)
            if not isinstance(multiplier, int) or multiplier < 1:
                raise ValueError("T_mult must be a positive integer")
        else:
            total = kwargs.pop("T_max", total)
        if total is None or total <= 0:
            raise ValueError(f"{name} requires a positive schedule length")
        kwargs.pop("eta_min", None)

        def lr_factor(step):
            if step < warmup:
                return step / max(1, warmup)
            if name == "cosine_with_restarts":
                period = total
                if multiplier == 1:
                    step %= period
                else:
                    while step >= period:
                        step -= period
                        period *= multiplier
                progress = step / period
            else:
                progress = min(1.0, (step - warmup) / max(1, total - warmup))
            cosine = 0.5 * (1.0 + math.cos(2.0 * math.pi * cycles * progress))
            return ratio + (1.0 - ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor, **kwargs)

    if name == "cosine":
        if 'total_iters' in kwargs:
            kwargs['T_max'] = kwargs.pop('total_iters')
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, **kwargs
        )
    elif name == "cosine_with_warmup":
        if 'num_warmup_steps' not in kwargs:
            print("WARNING: num_warmup_steps not in kwargs. Using default value of 1000")
            kwargs['num_warmup_steps'] = 1000

        num_training_steps = kwargs.pop('num_training_steps', None)
        if num_training_steps is None:
            num_training_steps = kwargs.pop('total_iters', None)
        else:
            kwargs.pop('total_iters', None)

        if num_training_steps is None:
            raise ValueError(
                "cosine_with_warmup requires total_iters or num_training_steps"
            )

        return get_cosine_schedule_with_warmup(
            optimizer,
            num_training_steps=num_training_steps,
            **kwargs,
        )
    elif name == "cosine_with_restarts":
        if 'total_iters' in kwargs:
            kwargs['T_0'] = kwargs.pop('total_iters')
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, **kwargs
        )
    elif name == "step":

        return torch.optim.lr_scheduler.StepLR(
            optimizer, **kwargs
        )
    elif name == "constant":
        if 'factor' not in kwargs:
            kwargs['factor'] = 1.0

        return torch.optim.lr_scheduler.ConstantLR(optimizer, **kwargs)
    elif name == "linear":

        return torch.optim.lr_scheduler.LinearLR(
            optimizer, **kwargs
        )
    elif name == 'constant_with_warmup':
        # see if num_warmup_steps is in kwargs
        if 'num_warmup_steps' not in kwargs:
            print(f"WARNING: num_warmup_steps not in kwargs. Using default value of 1000")
            kwargs['num_warmup_steps'] = 1000
        kwargs.pop('total_iters', None)
        return get_constant_schedule_with_warmup(optimizer, **kwargs)
    else:
        # try to use a diffusers scheduler
        print(f"Trying to use diffusers scheduler {name}")
        try:
            name = SchedulerType(name)
            schedule_func = TYPE_TO_SCHEDULER_FUNCTION[name]
            return schedule_func(optimizer, **kwargs)
        except Exception as e:
            print(e)
            pass
        raise ValueError(
            "Scheduler must be cosine, cosine_with_warmup, cosine_with_restarts, "
            "step, linear, constant_with_warmup or constant"
        )
