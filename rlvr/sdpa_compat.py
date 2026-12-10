"""Keep Transformers' grouped attention on the fused kernels available on T4."""

import torch
from transformers.integrations import sdpa_attention


def configure_grouped_attention():
    """Use explicit K/V repetition when fused SDPA cannot consume grouped heads.

    Transformers 4.57 selects enable_gqa=True for an unmasked CUDA call on
    PyTorch >=2.5, irrespective of the GPU. T4 has no Flash SDPA, and efficient
    SDPA requires equal Q/K/V head counts. Transformers already has the correct
    explicit-repeat fallback; select it for this hardware. Keep the existing
    mask, causal positioning, dropout, scale, cache and gradient behavior.
    """
    original = sdpa_attention.use_gqa_in_sdpa
    if getattr(original, "_rlvr_hardware_guard", False):
        return

    def compatible(attention_mask, key):
        if key.is_cuda and (
            torch.cuda.get_device_capability(key.device)[0] < 8
            or not torch.backends.cuda.flash_sdp_enabled()
        ):
            return False
        return original(attention_mask, key)

    compatible._rlvr_hardware_guard = True
    sdpa_attention.use_gqa_in_sdpa = compatible
