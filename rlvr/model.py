"""Memory-bounded Qwen2 QLoRA and completion-only log probabilities."""

import gc
import ctypes
import sys
import hashlib
import importlib.metadata
import json
import os
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from torch.utils.checkpoint import checkpoint
from huggingface_hub import snapshot_download
from .precision import configure_policy, policy_dtype


def load(config, adapter=None, training=False):
    arithmetic = config.get("policy_compute_dtype", "bfloat16")
    policy_dtype(config)
    if adapter and (Path(adapter) / "metadata.json").exists():
        metadata = json.loads((Path(adapter) / "metadata.json").read_text())
        if (
            metadata.get("policy_compute_dtype", "bfloat16") != arithmetic
            or metadata.get("policy_nf4_dequant_dtype", "bfloat16") != arithmetic
        ):
            raise ValueError("Adapter and policy arithmetic differ; use a matched configuration")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch is required; refusing a CPU fallback")
    torch.set_num_threads(2)
    torch.manual_seed(config["seed"])
    # Do not let SDPA silently choose a quadratic-memory implementation on 8 GB.
    # Both Flash and memory-efficient SDPA were forward/backward tested on Orin.
    torch.backends.cuda.enable_flash_sdp(torch.cuda.get_device_capability()[0] >= 8)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    from .sdpa_compat import configure_grouped_attention

    configure_grouped_attention()
    print("Loading pinned Qwen model with NF4 quantization...", flush=True)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    execution_identity = dict(
        model=config["model"],
        revision=config["revision"],
        torch=torch.__version__,
        bitsandbytes=importlib.metadata.version("bitsandbytes"),
        transformers=importlib.metadata.version("transformers"),
        quantization="nf4-double-bfloat16-v1",
    )
    base_files_digest = None
    if config.get("frozen_base_cache"):
        from .frozen_base import verify

        if config.get("expected_runtime_identity") != execution_identity:
            raise ValueError("Execution runtime differs from this device configuration")
        cache, identity, base_files_digest = verify(config)
    else:
        identity = execution_identity
        if config.get("expected_base_identity", identity) != identity:
            raise ValueError(
                "Model/quantization runtime differs from the frozen evaluation identity"
            )
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        cache = Path.home() / ".cache" / "rlvr" / "nf4" / key
    if adapter and base_files_digest:
        metadata = json.loads((Path(adapter) / "metadata.json").read_text())
        if (
            metadata.get("base_files_digest") != base_files_digest
            or metadata["base_identity"] != identity
        ):
            raise ValueError("Adapter was trained against different quantized weights")
    cached = (cache / "rlvr-base.json").exists()
    if cached and json.loads((cache / "rlvr-base.json").read_text()) != identity:
        raise ValueError("Quantized base cache identity mismatch")
    # Reload saved NF4 tensors, avoiding repeated BF16 -> NF4 conversion and
    # large CPU staging allocations on the same shared RAM used by CUDA.
    snapshot = (
        str(cache)
        if cached
        else snapshot_download(
            config["model"],
            revision=config["revision"],
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
        )
    )
    # Transformers 4.57.3 falsely detects freshly saved non-Mistral configs as
    # Mistral; explicitly retain Qwen's original tokenizer expression.
    tokenizer = AutoTokenizer.from_pretrained(snapshot, fix_mistral_regex=False)
    if sys.platform == "linux":
        # Shared-memory Jetson CUDA allocations cannot always reclaim the clean
        # weight-file pages populated by hashing. Discard only those pages before
        # the optional allocator warm-up; file contents and arithmetic stay fixed.
        for path in Path(snapshot).glob("*.safetensors"):
            with path.open("rb") as file:
                os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    base = AutoModelForCausalLM.from_pretrained(
        snapshot,
        **({} if cached else {"quantization_config": quantization}),
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    gc.collect()
    if sys.platform == "linux":
        # CPU staging allocations compete with CUDA for the same physical RAM
        # on Jetson. Return freed glibc arenas after quantized model loading.
        ctypes.CDLL(None).malloc_trim(0)
    torch.cuda.empty_cache()
    if not cached:
        temporary = cache.with_name(cache.name + f".tmp-{os.getpid()}")
        temporary.mkdir(parents=True, exist_ok=False)
        try:
            base.save_pretrained(temporary, safe_serialization=True)
            tokenizer.save_pretrained(temporary)
            (temporary / "rlvr-base.json").write_text(json.dumps(identity, sort_keys=True))
            temporary.rename(cache)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        gc.collect()
        if sys.platform == "linux":
            ctypes.CDLL(None).malloc_trim(0)
        torch.cuda.empty_cache()
    print(f"NF4 base cache: {cache} (reused={cached})", flush=True)
    if sys.platform == "linux":
        # Leave physical RAM available for Jetson's NvMap allocator. Source
        # weights are now copied to GPU; release only their clean file-cache
        # pages, without changing the files or other applications' caches.
        for directory in {Path(snapshot), cache}:
            for path in directory.glob("*.safetensors"):
                with path.open("rb") as file:
                    os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    # Adapter metadata must reference the pinned public base, not this machine's cache.
    base.name_or_path = config["model"]
    base.config._name_or_path = config["model"]
    if base.config.model_type != "qwen2":
        raise ValueError("The chunked-logprob path has been implemented for Qwen2 only")
    # Qwen's feed-forward network is independent at every token. Chunking its
    # sequence dimension preserves the computation and gradients while bounding
    # simultaneous gate/up/product activations during prefill and replay.
    mlp_chunk = config.get("mlp_chunk_size", 256)
    for layer in base.model.layers:
        original = layer.mlp.forward

        def bounded_mlp(x, _forward=original, _size=mlp_chunk):
            if x.shape[-2] <= _size:
                return _forward(x)
            return torch.cat([_forward(part) for part in x.split(_size, dim=-2)], dim=-2)

        layer.mlp.forward = bounded_mlp
    # PEFT's generic helper temporarily upcasts the vocabulary matrices to FP32.
    # That allocation OOMs on Orin before they can be cast back. Freeze explicitly
    # and retain BF16 frozen weights. Qwen RMSNorm already computes statistics in
    # FP32 internally; upcasting its frozen weights also promotes MLP activations
    # to FP32 and doubles their memory. PEFT keeps trainable LoRA weights in FP32.
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    if training:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if adapter:
        model = PeftModel.from_pretrained(base, str(adapter), is_trainable=training)
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                r=config["lora_rank"],
                lora_alpha=config["lora_alpha"],
                lora_dropout=0.0,
                target_modules=config["lora_targets"],
                bias="none",
                task_type="CAUSAL_LM",
                revision=config["revision"],
            ),
        )
    model.config.use_cache = not training
    model.train(training)
    configure_policy(model, config)
    model._rlvr_base_cache = str(cache)
    model._rlvr_base_identity = identity
    model._rlvr_execution_identity = execution_identity
    model._rlvr_base_files_digest = base_files_digest
    model._rlvr_policy_compute_dtype = arithmetic
    print(
        f"QLoRA ready: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} "
        f"trainable parameters; {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated",
        flush=True,
    )
    return model, tokenizer


def completion_logps(model, prompt_ids, completion_ids, config, gradient=False):
    with torch.autocast(device_type="cuda", dtype=policy_dtype(config)):
        return _completion_logps(model, prompt_ids, completion_ids, config, gradient)


def _completion_logps(model, prompt_ids, completion_ids, config, gradient=False):
    """No [sequence, vocabulary] tensor; checkpoint small vocabulary projections."""
    ids = torch.tensor([prompt_ids + completion_ids], device="cuda", dtype=torch.long)
    if not prompt_ids or not completion_ids:
        raise ValueError("Empty prompt/completion")
    base = model.get_base_model()
    hidden = base.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
    hidden = hidden[0, len(prompt_ids) - 1 : -1]
    labels = ids[0, len(prompt_ids) :]
    head = base.get_output_embeddings()

    def project(h, target):
        logits = head(h.to(head.weight.dtype)).float() / config["temperature"]
        return -F.cross_entropy(logits, target, reduction="none")

    chunks = []
    size = config["logprob_chunk_size"]
    for start in range(0, len(completion_ids), size):
        args = (hidden[start : start + size], labels[start : start + size])
        chunks.append(
            checkpoint(project, *args, use_reentrant=False) if gradient else project(*args)
        )
    return torch.cat(chunks)


def clipped_loss(logps, old_logps, advantage, epsilon):
    ratio = (logps - old_logps).exp()
    return -torch.minimum(
        ratio * advantage, ratio.clamp(1 - epsilon, 1 + epsilon) * advantage
    ).mean()


def memory():
    return {
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }


def save(model, optimizer, directory, metadata):
    from .core import write_json

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(directory, safe_serialization=True, save_embedding_layers=False)
    if optimizer is not None:
        torch.save(optimizer.state_dict(), directory / "optimizer.pt")
    write_json(
        directory / "metadata.json",
        {
            **metadata,
            "base_cache": model._rlvr_base_cache,
            "base_identity": model._rlvr_base_identity,
            "execution_identity": model._rlvr_execution_identity,
            "base_files_digest": model._rlvr_base_files_digest,
            "policy_compute_dtype": model._rlvr_policy_compute_dtype,
            "policy_nf4_dequant_dtype": model._rlvr_policy_compute_dtype,
        },
    )
