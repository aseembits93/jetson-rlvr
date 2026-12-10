import importlib.util
import tempfile
import unittest
from pathlib import Path

from rlvr.core import ROOT, load_config, read_json, write_json


class PrecisionProtocolTests(unittest.TestCase):
    def test_configuration_requires_supported_arithmetic(self):
        config = read_json(ROOT / "rlvr/configs/jetson-repair.json")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            config["policy_compute_dtype"] = "float16"
            write_json(path, config)
            self.assertEqual(load_config(path)["policy_compute_dtype"], "float16")
            config["policy_compute_dtype"] = "float32"
            write_json(path, config)
            with self.assertRaises(ValueError):
                load_config(path)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("bitsandbytes"),
        "requires training dependencies",
    )
    def test_inference_master_weights_stay_fp32_and_conversion_is_idempotent(self):
        import torch
        from rlvr.precision import configure_policy

        model = torch.nn.Module()
        model.layer = torch.nn.Module()
        model.layer.base = torch.nn.Parameter(torch.randn(8, 8).bfloat16(), requires_grad=False)
        model.layer.alias = torch.nn.Parameter(model.layer.base.data, requires_grad=False)
        model.layer.lora_A = torch.nn.Linear(8, 2, bias=False)
        model.requires_grad_(False)
        expected = model.layer.base.detach().half()
        master = model.layer.lora_A.weight.detach().clone()
        for _ in range(2):
            configure_policy(model, {"policy_compute_dtype": "float16"})
        torch.testing.assert_close(model.layer.base, expected, rtol=0, atol=0)
        torch.testing.assert_close(model.layer.alias, expected, rtol=0, atol=0)
        self.assertEqual(model.layer.lora_A.weight.dtype, torch.float32)
        torch.testing.assert_close(model.layer.lora_A.weight, master, rtol=0, atol=0)

    @unittest.skipUnless(importlib.util.find_spec("peft"), "requires training dependencies")
    def test_adapter_rejects_mismatched_arithmetic_before_loading(self):
        from rlvr.model import load

        with tempfile.TemporaryDirectory() as temp:
            write_json(Path(temp) / "metadata.json", {"policy_compute_dtype": "float16"})
            with self.assertRaisesRegex(ValueError, "arithmetic differ"):
                load({}, temp)
            # An early FP16 prototype still decoded cached weights as BF16.
            # It must not silently resume under the corrected decoding policy.
            with self.assertRaisesRegex(ValueError, "arithmetic differ"):
                load({"policy_compute_dtype": "float16"}, temp)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("bitsandbytes"),
        "requires training dependencies",
    )
    def test_nf4_precision_preserves_codes_and_nested_scales(self):
        import torch
        import bitsandbytes as bnb
        from rlvr.precision import configure_policy

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA NF4 quantization")
        model = bnb.nn.Linear4bit(
            64,
            64,
            bias=False,
            compute_dtype=torch.bfloat16,
            compress_statistics=True,
            quant_type="nf4",
        )
        model = model.to(dtype=torch.bfloat16).cuda().requires_grad_(False)
        state = model.weight.quant_state
        self.assertEqual(state.dtype, torch.bfloat16)
        self.assertIsNotNone(state.state2)
        codes = model.weight.data.clone()
        scales = state.absmax.clone()
        nested_scales = state.state2.absmax.clone()
        nested_dtype = state.state2.dtype
        configure_policy(model, {"policy_compute_dtype": "float16"})
        self.assertEqual(model.compute_dtype, torch.float16)
        self.assertEqual(state.dtype, torch.float16)
        self.assertEqual(state.state2.dtype, nested_dtype)
        for actual, expected in (
            (model.weight.data, codes),
            (state.absmax, scales),
            (state.state2.absmax, nested_scales),
        ):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
