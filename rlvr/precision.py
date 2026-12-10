"""Explicit policy arithmetic over an unchanged, cached NF4 base."""


def policy_dtype(config):
    import torch

    name = config.get("policy_compute_dtype", "bfloat16")
    if name not in ("bfloat16", "float16"):
        raise ValueError("Policy compute dtype must be bfloat16 or float16")
    return getattr(torch, name)


def cast_frozen_half(parameter, chunk_size=1024**2):
    """Convert BF16 storage in bounded blocks before constructing any graph."""
    import torch

    if (
        parameter.requires_grad
        or not parameter.is_contiguous()
        or parameter.dtype != torch.bfloat16
    ):
        raise ValueError("In-place half conversion requires a contiguous frozen BF16 parameter")
    original = parameter.data.reshape(-1)
    converted = original.view(torch.float16)
    with torch.no_grad():
        for start in range(0, original.numel(), chunk_size):
            converted[start : start + chunk_size].copy_(
                original[start : start + chunk_size].to(torch.float16)
            )
        parameter.data = converted.reshape(parameter.shape)


def configure_policy(model, config):
    import torch
    import bitsandbytes as bnb

    dtype = policy_dtype(config)
    if dtype == torch.bfloat16:
        return
    converted_ranges = set()
    for name, parameter in model.named_parameters():
        # Inference adapters also keep FP32 master weights even though their
        # requires_grad flags are false. Autocast controls the LoRA matmuls.
        if (
            parameter.is_floating_point()
            and not parameter.requires_grad
            and ".lora_" not in name
            and not name.startswith("lora_")
        ):
            if parameter.dtype == torch.bfloat16:
                start = parameter.data_ptr()
                end = start + parameter.numel() * parameter.element_size()
                key = (start, end)
                if any(start < b and a < end and key != (a, b) for a, b in converted_ranges):
                    raise ValueError("Partially overlapping frozen parameters are unsupported")
                if key in converted_ranges:
                    parameter.data = parameter.data.view(dtype)
                else:
                    cast_frozen_half(parameter)
                    converted_ranges.add(key)
            else:
                parameter.data = parameter.data.to(dtype)
    for module in model.modules():
        if isinstance(module, bnb.nn.Linear4bit):
            module.compute_dtype = dtype
            module.compute_type_is_set = True
            # Batched matmul dequantizes using this stored dtype, whereas the
            # single-token GEMV kernel follows the activation dtype. Align both
            # paths; cached NF4 bytes and nested FP32 scale metadata stay intact.
            if module.weight.quant_state is None:
                raise ValueError("Expected initialized NF4 quantization state")
            module.weight.quant_state.dtype = dtype
    torch.cuda.empty_cache()
