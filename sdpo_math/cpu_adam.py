"""CPU AdamW for FP32 FSDP1 shards, with the native optimizer checkpoint format."""

from collections import defaultdict
from contextlib import contextmanager
from functools import wraps

import torch


def install_cpu_adam(optimizer, *, stream_parameters=False):
    """Move parameters only for AdamW.step/load; keep FSDP ownership on NPU."""
    if type(optimizer) is not torch.optim.AdamW:
        raise TypeError("This adapter requires the native AdamW optimizer")
    if any(group.get(key) for group in optimizer.param_groups
           for key in ("fused", "capturable", "differentiable")):
        raise ValueError("CPU AdamW requires non-fused, non-capturable updates")
    native_step = optimizer.step
    native_load = optimizer.load_state_dict

    @contextmanager
    def cpu_parameters(copy_gradients):
        originals = [list(group["params"]) for group in optimizer.param_groups]
        proxies = {}
        for parameters in originals:
            for parameter in parameters:
                if parameter.dtype != torch.float32:
                    raise TypeError("Expected FP32 local FSDP master shards")
                proxy = torch.nn.Parameter(parameter.detach().to("cpu", copy=True))
                if copy_gradients and parameter.grad is not None:
                    proxy.grad = parameter.grad.detach().to("cpu", copy=True)
                proxies[parameter] = proxy
        for group, parameters in zip(optimizer.param_groups, originals, strict=True):
            group["params"] = [proxies[parameter] for parameter in parameters]
        optimizer.state = defaultdict(
            dict, {proxies.get(param, param): state for param, state in optimizer.state.items()}
        )
        try:
            yield proxies
        finally:
            by_proxy = {proxy: parameter for parameter, proxy in proxies.items()}
            optimizer.state = defaultdict(
                dict, {by_proxy.get(proxy, proxy): state for proxy, state in optimizer.state.items()}
            )
            for group, parameters in zip(optimizer.param_groups, originals, strict=True):
                group["params"] = parameters

    @wraps(native_step)
    @torch.no_grad()
    def step(closure=None):
        if closure is not None:
            raise ValueError("Closures are unsupported for sharded CPU AdamW")
        def update():
            with cpu_parameters(copy_gradients=True) as proxies:
                value = native_step()
                for parameter, proxy in proxies.items():
                    if parameter.grad is not None:
                        parameter.copy_(proxy)
            return value

        if not stream_parameters:
            return update()
        # AdamW acts independently per parameter. Preserve group options and step each tensor once.
        groups = [group["params"] for group in optimizer.param_groups]
        try:
            for index in range(max(map(len, groups))):
                for group, params in zip(optimizer.param_groups, groups, strict=True):
                    group["params"] = params[index:index+1]
                update()
        finally:
            for group, params in zip(optimizer.param_groups, groups, strict=True):
                group["params"] = params

    @wraps(native_load)
    def load(state_dict):
        with cpu_parameters(copy_gradients=False):
            return native_load(state_dict)

    optimizer.step = step
    optimizer.load_state_dict = load
