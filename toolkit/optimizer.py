import torch


def get_optimizer(
        params,
        optimizer_type='adam',
        learning_rate=1e-6,
        optimizer_params=None
):
    optimizer_params = dict(optimizer_params or {})
    lower_type = optimizer_type.lower()
    if lower_type in ("automagic", "automagic2", "automagic3", "adafactor", "adagrad"):
        optimizer_params.pop("betas", None)
    if lower_type == "ademamix8bit" and len(optimizer_params.get("betas", ())) == 2:
        optimizer_params["betas"] = (*optimizer_params["betas"], 0.9999)

    with_eps = {"eps": 1e-6, **optimizer_params}
    if lower_type.startswith("dadaptation"):
        # dadaptation optimizer does not use standard learning rate. 1 is the default value
        import dadaptation
        print("Using DAdaptAdam optimizer")
        use_lr = learning_rate
        if use_lr < 0.1:
            # dadaptation uses different lr that is values of 0.1 to 1.0. default to 1.0
            use_lr = 1.0
        if lower_type.endswith('lion'):
            optimizer = dadaptation.DAdaptLion(params, lr=use_lr, **with_eps)
        elif lower_type.endswith('adam'):
            optimizer = dadaptation.DAdaptLion(params, lr=use_lr, **with_eps)
        elif lower_type == 'dadaptation':
            # backwards compatibility
            optimizer = dadaptation.DAdaptAdam(params, lr=use_lr, **with_eps)
            # warn user that dadaptation is deprecated
            print("WARNING: Dadaptation optimizer type has been changed to DadaptationAdam. Please update your config.")
    elif lower_type.startswith("prodigy8bit"):
        from toolkit.optimizers.prodigy_8bit import Prodigy8bit
        print("Using Prodigy optimizer")
        use_lr = learning_rate
        if use_lr < 0.1:
            # dadaptation uses different lr that is values of 0.1 to 1.0. default to 1.0
            use_lr = 1.0

        print(f"Using lr {use_lr}")
        # let net be the neural network you want to train
        # you can choose weight decay value based on your problem, 0 by default
        optimizer = Prodigy8bit(params, lr=use_lr, **with_eps)
    elif lower_type.startswith("prodigy"):
        from prodigyopt import Prodigy

        print("Using Prodigy optimizer")
        use_lr = learning_rate
        if use_lr < 0.1:
            # dadaptation uses different lr that is values of 0.1 to 1.0. default to 1.0
            use_lr = 1.0

        print(f"Using lr {use_lr}")
        # let net be the neural network you want to train
        # you can choose weight decay value based on your problem, 0 by default
        optimizer = Prodigy(params, lr=use_lr, **with_eps)
    elif lower_type == "adam8":
        from toolkit.optimizers.adam8bit import Adam8bit

        optimizer = Adam8bit(params, lr=learning_rate, **with_eps)
    elif lower_type == "adamw8":
        from toolkit.optimizers.adam8bit import Adam8bit

        optimizer = Adam8bit(params, lr=learning_rate, decouple=True, **with_eps)
    elif lower_type.endswith("8bit"):
        import bitsandbytes

        if lower_type == "adam8bit":
            return bitsandbytes.optim.Adam8bit(params, lr=learning_rate, **with_eps)
        if lower_type == "ademamix8bit":
            return bitsandbytes.optim.AdEMAMix8bit(params, lr=learning_rate, **with_eps)
        elif lower_type == "adamw8bit":
            return bitsandbytes.optim.AdamW8bit(params, lr=learning_rate, **with_eps)
        elif lower_type == "lion8bit":
            return bitsandbytes.optim.Lion8bit(params, lr=learning_rate, **optimizer_params)
        else:
            raise ValueError(f'Unknown optimizer type {optimizer_type}')
    elif lower_type == 'adam':
        optimizer = torch.optim.Adam(params, lr=float(learning_rate), **with_eps)
    elif lower_type in ('adamw', 'adamw_fused'):
        if lower_type == 'adamw_fused' or optimizer_params.get('fused'):
            # Materialize iterators once, including generators inside parameter groups.
            params = list(params)
            trainable = []
            for i, group in enumerate(params):
                if isinstance(group, dict):
                    values = group['params']
                    values = [values] if isinstance(values, torch.Tensor) else list(values)
                    params[i] = dict(group, params=values)
                else:
                    values = [group]
                trainable.extend(p for p in values if p.requires_grad)
            fused = torch.cuda.is_available() and bool(trainable) and all(p.is_cuda for p in trainable)
            if not fused:
                print("WARNING: Fused AdamW requires CUDA training parameters. Using standard AdamW.")
            optimizer_params['fused'] = fused
            if fused:
                optimizer_params.pop('foreach', None)
        optimizer_params.setdefault('eps', 1e-6)
        optimizer = torch.optim.AdamW(params, lr=float(learning_rate), **optimizer_params)
    elif lower_type == 'lion':
        try:
            from lion_pytorch import Lion
            return Lion(params, lr=learning_rate, **optimizer_params)
        except ImportError:
            raise ImportError("Please install lion_pytorch to use Lion optimizer -> pip install lion-pytorch")
    elif lower_type == 'adagrad':
        optimizer = torch.optim.Adagrad(params, lr=float(learning_rate), **optimizer_params)
    elif lower_type == 'adafactor':
        from toolkit.optimizers.adafactor import Adafactor
        if 'relative_step' not in optimizer_params:
            optimizer_params['relative_step'] = False
        if 'scale_parameter' not in optimizer_params:
            optimizer_params['scale_parameter'] = False
        if 'warmup_init' not in optimizer_params:
            optimizer_params['warmup_init'] = False
        optimizer = Adafactor(params, lr=float(learning_rate), **optimizer_params)
    elif lower_type == 'automagic':
        from toolkit.optimizers.automagic import Automagic
        optimizer = Automagic(params, lr=float(learning_rate), **optimizer_params)
    elif lower_type == 'automagic2':
        from toolkit.optimizers.automagic2 import Automagic2
        optimizer = Automagic2(params, lr=float(learning_rate), **optimizer_params)
    elif lower_type == 'automagic3':
        from toolkit.optimizers.automagic3 import Automagic3
        optimizer = Automagic3(params, lr=float(learning_rate), **optimizer_params)
    elif lower_type == 'automagicexperiment':
        from toolkit.optimizers.automagicEXPERIMENT import AutomagicEXPERIMENT
        optimizer = AutomagicEXPERIMENT(params, lr=float(learning_rate), **optimizer_params)
    elif lower_type == 'adamconvrot':
        from toolkit.optimizers.adamconvrot import AdamConvRot
        if 'eps' not in optimizer_params:
            optimizer_params['eps'] = 1e-6
        optimizer = AdamConvRot(params, lr=float(learning_rate), **optimizer_params)
    else:
        raise ValueError(f'Unknown optimizer type {optimizer_type}')
    return optimizer
