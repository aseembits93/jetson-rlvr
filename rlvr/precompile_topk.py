"""Bake FlashInfer's unmodified SM87 baseline into its supported AOT directory."""

import shutil

from flashinfer.jit.topk import gen_topk_module

spec = gen_topk_module()
spec.build()
spec.aot_path.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(spec.jit_library_path, spec.aot_path)
spec.aot_path.chmod(0o444)
print(f"Installed trusted FlashInfer AOT module: {spec.aot_path}", flush=True)
