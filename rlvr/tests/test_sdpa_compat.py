"""Real T4 forward/backward regression for prefill, chunked prefill and decode."""

import importlib.util
import os
from types import SimpleNamespace
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("torch") and os.getenv("RLVR_SDPA_TEST") == "1",
    "requires the T4 CUDA environment and RLVR_SDPA_TEST=1",
)
class T4GroupedAttentionTests(unittest.TestCase):
    def test_generation_and_gradient_match_explicit_grouped_reference(self):
        import torch
        from torch.nn.attention import sdpa_kernel, SDPBackend
        from transformers.integrations import sdpa_attention
        from rlvr.sdpa_compat import configure_grouped_attention

        self.assertEqual(torch.cuda.get_device_capability(), (7, 5))
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        configure_grouped_attention()
        configure_grouped_attention()  # Idempotent across model reloads.
        module = SimpleNamespace(num_key_value_groups=7, is_causal=True)
        for qlen, klen, masked in [(512, 512, False), (512, 1024, True), (1, 8192, False)]:
            with self.subTest(qlen=qlen, klen=klen, masked=masked):
                torch.manual_seed(1024)
                q = torch.randn(
                    1, 28, qlen, 128, device="cuda", dtype=torch.float16, requires_grad=True
                )
                k = torch.randn(
                    1, 4, klen, 128, device="cuda", dtype=torch.float16, requires_grad=True
                )
                v = torch.randn_like(k, requires_grad=True)
                mask = None
                if masked:
                    mask = torch.arange(klen, device="cuda")[None, :] <= (
                        torch.arange(qlen, device="cuda")[:, None] + klen - qlen
                    )
                    mask = mask[None, None]
                self.assertFalse(sdpa_attention.use_gqa_in_sdpa(mask, k))
                actual, _ = sdpa_attention.sdpa_attention_forward(
                    module, q, k, v, mask, scaling=128**-0.5
                )
                actual.float().square().sum().backward()
                gradients = [t.grad.clone() for t in (q, k, v)]
                refs = [t.detach().clone().requires_grad_() for t in (q, k, v)]
                with sdpa_kernel(SDPBackend.MATH):
                    expected = (
                        torch.nn.functional.scaled_dot_product_attention(
                            refs[0],
                            refs[1].repeat_interleave(7, dim=1),
                            refs[2].repeat_interleave(7, dim=1),
                            attn_mask=mask,
                            is_causal=qlen > 1 and mask is None,
                            scale=128**-0.5,
                        )
                        .transpose(1, 2)
                        .contiguous()
                    )
                    expected.float().square().sum().backward()
                torch.testing.assert_close(actual, expected, rtol=0.005, atol=0.002)
                for actual_gradient, ref in zip(gradients, refs):
                    torch.testing.assert_close(actual_gradient, ref.grad, rtol=0.03, atol=0.015)
                del q, k, v, actual, expected, gradients, refs
                torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
