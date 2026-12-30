import functools
import gc
import time

import torch


def cuda_workspace(device):
    """Bytes available for new tensors, including cached blocks and a 5% safety margin."""
    free, total = torch.cuda.mem_get_info(device)
    capacity = min(free + torch.cuda.memory_reserved(device),
                   int(total * torch.cuda.get_per_process_memory_fraction(device)))
    return max(0, capacity * 19 // 20 - torch.cuda.memory_allocated(device))


def flush(*, generation: int = 2) -> None:
    """Collect the requested GC generation and release unused CUDA cache blocks."""
    gc.collect(generation)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def stage_timed(label: str):
    """Decorator: print ``label: <seconds>s`` after the wrapped callable returns."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            started = time.time()
            try:
                return fn(*args, **kwargs)
            finally:
                print(f"{label}: {time.time() - started}s")

        return wrapper

    return decorate


def cuda_inference_amp_dtype(parameter_dtype: torch.dtype) -> torch.dtype:
    """Use geometry weight precision for CUDA AMP; fp32 weights infer in fp16."""
    if parameter_dtype in (torch.float16, torch.bfloat16):
        return parameter_dtype
    return torch.float16
