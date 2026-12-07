"""Where a run computes: the config's device, and getting tensors there.

Two moves, both made once, in assembly.build: every module that holds parameters or
buffers goes to the device before the optimizer is created, and the loader is wrapped
so every batch arrives there. The stepper, the callbacks and the validation runner
all take their batches from that loader, so none of them needs to know the device.

Data loading and the random generators stay on the CPU (the noise sampler draws there
and moves the path), so a seed gives the same run on either device up to float
rounding. A CPU run is left exactly as it was: nothing is moved and nothing wrapped.
"""

import dataclasses

import torch


def resolve_device(name: str) -> torch.device:
    """cfg.device -> a torch.device, failing now rather than at the first tensor.

    Raises:
        ValueError: a CUDA device on a machine without one, or past the device count
    """
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"device: {name} but CUDA is not available here "
                             f"(torch {torch.__version__}); set device: cpu")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"device: {name} but only {torch.cuda.device_count()} CUDA "
                             f"device(s) exist")
    return device


def to_device(obj, device):
    """``obj`` with every tensor inside it on ``device``.

    Recurses into lists, tuples, dicts and dataclass instances (Shape, CohortBatch);
    anything else -- numpy point fields, numbers, None -- is returned as it is.
    """
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {key: to_device(value, device) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        moved = [to_device(item, device) for item in obj]
        return type(obj)(*moved) if hasattr(obj, "_fields") else type(obj)(moved)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.replace(obj, **{f.name: to_device(getattr(obj, f.name), device)
                                           for f in dataclasses.fields(obj) if f.init})
    return obj


class DeviceLoader:
    """A loader whose batches arrive on ``device``; everything else is the loader's."""

    def __init__(self, loader, device):
        self.loader = loader
        self.device = device

    def __iter__(self):
        for batch in self.loader:
            yield to_device(batch, self.device)

    def __getattr__(self, name):
        return getattr(self.loader, name)
