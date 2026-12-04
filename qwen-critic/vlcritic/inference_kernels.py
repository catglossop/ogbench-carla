"""Explicit kernel selection for the Qwen3.5 architecture used by Qwen3.8."""
import inspect

_TORCH_FUNCTIONS = {}


def _supported_arguments(function):
    parameters = tuple(inspect.signature(function).parameters)

    def wrapped(*args, **kwargs):
        return function(*args, **{key: value for key, value in kwargs.items() if key in parameters})

    return wrapped


def _torch_function(function):
    if hasattr(function, "forward"):
        function = inspect.getclosurevars(function.forward).nonlocals.get("func", function)
    function = inspect.unwrap(function)
    if not inspect.isfunction(function) or not function.__module__.startswith("transformers."):
        raise RuntimeError("Unable to select the PyTorch reference kernel; set USE_HUB_KERNELS=0")
    return function


def configure_inference_kernels(model_config, implementation="torch"):
    if model_config.model_type != "qwen3_5":
        if implementation != "torch":
            raise ValueError("Explicit FLA kernels require the qwen3_5 architecture")
        return
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

    names = (
        "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
        "causal_conv1d_fn", "causal_conv1d_update",
    )
    if not _TORCH_FUNCTIONS:
        _TORCH_FUNCTIONS.update({name: _torch_function(getattr(modeling, name)) for name in names})
    if implementation == "torch":
        for name in names:
            setattr(modeling, name, _TORCH_FUNCTIONS[name])
    elif implementation == "fla":
        from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
        from fla.ops.gated_delta_rule import (
            chunk_gated_delta_rule,
            fused_recurrent_gated_delta_rule,
        )

        implementations = (
            chunk_gated_delta_rule, fused_recurrent_gated_delta_rule,
            causal_conv1d_fn, causal_conv1d_update,
        )
        for name, function in zip(names, implementations):
            setattr(modeling, name, _supported_arguments(function))
    else:
        raise ValueError(f"Unknown inference kernels: {implementation}")
