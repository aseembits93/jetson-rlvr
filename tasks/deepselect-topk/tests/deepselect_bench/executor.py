"""Untrusted execution endpoint. It has no authority to grade or write rewards."""
import argparse
import importlib.util
import socket

import torch

from .policy import guarded, submission_guard
from bench_common.wire import receive, send
from bench_common.tensors import tensor_from_description


def load(path):
    spec = importlib.util.spec_from_file_location("submission", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "topk", None)):
        raise ValueError("submission must define topk")
    return module.topk


def serve(sock, implementation, kind):
    torch.set_num_threads(1)
    if implementation == "reference":
        from .reference import topk as fn
    elif kind == "agent":
        with submission_guard():
            fn = load(implementation)
        fn = guarded(fn)
    else:
        fn = load(implementation)
    send(sock, {"ready": True})
    x = end = None
    with torch.inference_mode():
        while True:
            request, descriptors = receive(sock)
            if request["op"] == "close":
                return
            if request["op"] == "prepare":
                x = end = None
                x = tensor_from_description(request["x"], descriptors)
                end = tensor_from_description(request["end"], descriptors)
                options = request["options"]
                options["indices_type"] = getattr(torch, options["indices_type"])
                options["end"] = end
                k = request["k"]
                send(sock, {"ready": True})
            elif request["op"] == "run":
                label = request.get("profile_label")
                if label:
                    # Diagnostic runs only: drain ALL streams before/after fn.
                    # Ordinary correctness calls do not add this synchronization.
                    torch.cuda.synchronize()
                    torch.cuda.nvtx.range_push(label)
                try:
                    result = fn(x, k, **options)
                    if label:
                        torch.cuda.synchronize()
                finally:
                    if label:
                        torch.cuda.nvtx.range_pop()
                if not isinstance(result, tuple) or len(result) != 2:
                    raise ValueError("return a (values, indices) tuple")
                descriptions, payloads = [], []
                for tensor in result:
                    if tensor is None:
                        descriptions.append(None)
                        continue
                    if not isinstance(tensor, torch.Tensor):
                        raise ValueError("output must be a tensor or None")
                    # The supervisor checks every byte against its private inputs.
                    raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
                    descriptions.append({"shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch."),
                                         "device": tensor.device.type, "bytes": len(raw)})
                    payloads.append(raw)
                send(sock, {"outputs": descriptions})
                for raw in payloads:
                    sock.sendall(raw)
            else:
                raise ValueError("unknown operation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--implementation", required=True)
    parser.add_argument("--kind", required=True)
    args = parser.parse_args()
    sock = socket.socket(fileno=args.fd)
    try:
        serve(sock, args.implementation, args.kind)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        try:
            send(sock, {"error": f"{type(exc).__name__}: {str(exc)[:2000]}"})
        except OSError:
            pass
        raise SystemExit(1)


if __name__ == "__main__":
    main()
