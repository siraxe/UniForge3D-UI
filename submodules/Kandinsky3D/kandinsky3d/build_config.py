"""Pure environment configuration helpers for native extension builds."""


def configure_torch_arch_list(environ, detected_arch: str) -> str:
    """Use the detected GPU architecture only when the caller supplied no list."""
    environ.setdefault("TORCH_CUDA_ARCH_LIST", detected_arch)
    return environ["TORCH_CUDA_ARCH_LIST"]
