"""Opt-in, job-local entropy memory fix; does not edit the shared veRL install.

The padded FSDP engine calls entropy_from_logits directly, ignoring its chunk
configuration. Install a lazy import hook only for explicitly opted-in jobs.
"""

import importlib.abc
import importlib.machinery
import os
import sys


def _patch_ipc_capability(module):
    """Cache successful immutable capability checks, never invent a result."""
    import threading
    import time

    original = module.PlatformNPU.is_ipc_supported
    if getattr(original, "scienceworld_cached", False):
        return
    cache = {}
    lock = threading.Lock()

    def is_ipc_supported(self):
        pid = os.getpid()
        with lock:
            if pid not in cache:
                for attempt in range(3):
                    try:
                        cache[pid] = original(self)
                        print(
                            f"[ScienceWorld runtime] IPC capability checked and cached: {cache[pid]}",
                            file=sys.stderr,
                        )
                        break
                    except RuntimeError as error:
                        # Device-health or version-format failures remain fatal.
                        # Only the upstream CLI-query failure gets bounded retries.
                        if (
                            "Failed to execute npu-smi command:" not in str(error)
                            or attempt == 2
                        ):
                            raise
                        print(
                            f"[ScienceWorld runtime] npu-smi capability query retry {attempt + 1}/2: {error}",
                            file=sys.stderr,
                        )
                        time.sleep(0.25 * (attempt + 1))
            return cache[pid]

    is_ipc_supported.scienceworld_cached = True
    is_ipc_supported.original = original
    module.PlatformNPU.is_ipc_supported = is_ipc_supported


def _patch(module):
    if getattr(module.entropy_from_logits, "scienceworld_chunked", False):
        return
    original = module.entropy_from_logits
    chunk_size = int(os.environ.get("SCIENCEWORLD_ENTROPY_CHUNK_SIZE", "256"))
    if chunk_size < 1:
        raise ValueError("SCIENCEWORLD_ENTROPY_CHUNK_SIZE must be positive")

    def chunked_entropy(logits):
        torch = module.torch
        flat = logits.reshape(-1, logits.shape[-1])
        outputs = []
        for chunk in flat.split(chunk_size, dim=0):
            if torch.is_grad_enabled() and chunk.requires_grad:
                from torch.utils.checkpoint import checkpoint

                outputs.append(checkpoint(original, chunk, use_reentrant=False))
            else:
                outputs.append(original(chunk))
        if not outputs:
            return original(logits)
        return torch.cat(outputs).reshape(logits.shape[:-1])

    chunked_entropy.scienceworld_chunked = True
    chunked_entropy.original = original
    module.entropy_from_logits = chunked_entropy
    print(
        f"[ScienceWorld runtime] chunked entropy active: chunk={chunk_size}, gradient checkpointing enabled",
        file=sys.stderr,
    )
    if os.environ.get("SCIENCEWORLD_CHUNKED_LOGPROBS") == "1":
        original_logprobs = module.logprobs_from_logits_torch_npu
        torch = module.torch

        class ChunkedLogprobs(torch.autograd.Function):
            @staticmethod
            def forward(ctx, logits, labels):
                ctx.save_for_backward(logits, labels)
                flat = logits.reshape(-1, logits.shape[-1])
                targets = labels.reshape(-1)
                values = [
                    original_logprobs(
                        flat[start : start + chunk_size],
                        targets[start : start + chunk_size],
                    )
                    for start in range(0, flat.shape[0], chunk_size)
                ]
                return torch.cat(values).reshape(logits.shape[:-1])

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, grad_output):
                logits, labels = ctx.saved_tensors
                flat = logits.reshape(-1, logits.shape[-1])
                targets = labels.reshape(-1)
                weights = grad_output.reshape(-1)
                # Allocate the full gradient ONCE. SliceBackward for separate
                # chunks otherwise creates one full vocabulary gradient per slice.
                gradient = torch.empty_like(flat)
                for start in range(0, flat.shape[0], chunk_size):
                    with torch.enable_grad():
                        chunk = (
                            flat[start : start + chunk_size]
                            .detach()
                            .requires_grad_(True)
                        )
                        lp = original_logprobs(
                            chunk, targets[start : start + chunk_size]
                        )
                        g = torch.autograd.grad(
                            lp, chunk, weights[start : start + chunk_size]
                        )[0]
                    gradient[start : start + chunk_size].copy_(g)
                    del chunk, lp, g
                return gradient.reshape(logits.shape), None

        def chunked_logprobs(logits, labels):
            flat = logits.reshape(-1, logits.shape[-1])
            flat_labels = labels.reshape(-1)
            if flat.shape[0] != flat_labels.shape[0]:
                raise ValueError(
                    "Logits and labels must contain the same number of tokens"
                )
            if flat.shape[0] == 0:
                return original_logprobs(logits, labels)
            return ChunkedLogprobs.apply(logits, labels)

        chunked_logprobs.scienceworld_chunked = True
        chunked_logprobs.original = original_logprobs
        module.logprobs_from_logits_torch_npu = chunked_logprobs
        print(
            f"[ScienceWorld runtime] chunked NPU logprobs active: chunk={chunk_size}, single-buffer backward",
            file=sys.stderr,
        )


class _Loader(importlib.abc.Loader):
    def __init__(self, loader, patcher):
        self.loader = loader
        self.patcher = patcher

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        self.patcher(module)

    def __getattr__(self, name):
        return getattr(self.loader, name)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        patches = {}
        if os.environ.get("SCIENCEWORLD_CHUNKED_ENTROPY") == "1":
            patches["verl.utils.torch_functional"] = _patch
        if os.environ.get("SCIENCEWORLD_CACHE_IPC_SUPPORT") == "1":
            patches["verl.plugin.platform.platform_npu"] = _patch_ipc_capability
        if fullname not in patches:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader, patches[fullname])
        return spec


if os.environ.get("SCIENCEWORLD_CHUNKED_ENTROPY") == "1":
    name = "verl.utils.torch_functional"
    if name in sys.modules:
        _patch(sys.modules[name])
    else:
        sys.meta_path.insert(0, _Finder())
elif os.environ.get("SCIENCEWORLD_CACHE_IPC_SUPPORT") == "1":
    sys.meta_path.insert(0, _Finder())
