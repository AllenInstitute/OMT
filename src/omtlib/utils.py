"""Support functions for the solvers: device selection for the CPU / GPU code paths.

The synthetic data generators that used to live in omt/src/utils.py are in
experiments/Synthetic/synthetic_data.py.
"""


# -----------------------------------------------------------------------------
# Device handling (shared by the CPU / GPU code paths)
# -----------------------------------------------------------------------------
def resolve_device(device=None):
    """Normalise a device specification.

    ``None`` / ``'cpu'`` -> ``'cpu'`` (the CPU code path, default everywhere).
    ``'auto'`` -> ``torch.device('cuda')`` if a GPU is available, else ``'cpu'``.
    ``'cuda'``, ``'cuda:1'`` or a ``torch.device`` -> that ``torch.device``.
    """
    if device is None:
        return 'cpu'
    if isinstance(device, str):
        if device == 'cpu':
            return 'cpu'
        try:
            import torch
        except ImportError as e:
            if device == 'auto':
                return 'cpu'
            raise ImportError("GPU execution needs PyTorch (pip install torch).") from e
        if device == 'auto':
            return torch.device('cuda') if torch.cuda.is_available() else 'cpu'
        device = torch.device(device)
    if getattr(device, 'type', None) == 'cpu':
        return 'cpu'
    if getattr(device, 'type', None) == 'cuda':
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(f"Device {device} requested but CUDA is not available.")
    return device


def is_cuda(device):
    """True if ``device`` (after :func:`resolve_device`) is a CUDA device."""
    return getattr(device, 'type', None) == 'cuda'


def gpu_available():
    """True if PyTorch is installed and sees a CUDA device."""
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()
