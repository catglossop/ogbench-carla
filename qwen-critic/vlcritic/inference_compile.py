"""Compile frozen Qwen forward calls without replacing the PEFT/model hierarchy."""
import torch


def configure_inference_compile(model, *, enabled=False, mode="default", backend="inductor"):
    previous = getattr(model, "_critic_compile_status", None)
    if previous is not None:
        raise ValueError("Configure compilation once, before creating the critic")
    status = dict(enabled=bool(enabled), mode=mode, backend=backend,
                  dynamic=True, fullgraph=False, compilation="disabled")
    if enabled:
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Inference compilation requires an eval-mode frozen model")
        target = model.get_base_model() if hasattr(model, "get_base_model") else model
        device_map = getattr(target, "hf_device_map", {})
        if "disk" in device_map.values() or ("cpu" in device_map.values() and len(set(device_map.values())) > 1):
            raise ValueError("Use --no-torch-compile for CPU/disk-offloaded models")
        # Both PEFT scoring and generate() eventually call this same forward.
        # Compile the callable, preserving generate, config, adapter methods,
        # checkpoint keys, and mutable multimodal RoPE/cache attributes.
        target.forward = torch.compile(target.forward, backend=backend, mode=mode,
                                       dynamic=True, fullgraph=False)
        status["compilation"] = "lazy_on_first_call"
        status["target"] = type(target).__name__ + ".forward"
    model._critic_compile_status = status
    return status
