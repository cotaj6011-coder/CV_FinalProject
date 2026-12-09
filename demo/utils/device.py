"""裝置選擇與 Apple MPS 相容性處理。"""

import torch


def resolve_device(name):
    device = torch.device(name)
    if device.type == "cpu":
        return device
    if device.type == "mps" and torch.backends.mps.is_available():
        return device
    if device.type == "cuda" and torch.cuda.is_available():
        if device.index is None or device.index < torch.cuda.device_count():
            return device
    raise ValueError(f"目前環境無法使用裝置 {name}。")


def available_devices():
    names = ["cpu"]
    if torch.backends.mps.is_available():
        names.append("mps")
    if torch.cuda.is_available():
        names.append("cuda:0")
    return names


def mps_unsupported(error, device):
    message = str(error).lower()
    return str(device).split(":")[0] == "mps" and (
        isinstance(error, NotImplementedError)
        or any(fragment in message for fragment in (
            "not currently implemented for the mps", "not implemented for 'mps'",
            "not implemented for mps", "not supported on mps", "mps does not support",
            "mps backend out of memory",
        ))
        or ("could not run" in message and "mps" in message)
    )


def run_with_cpu_fallback(device, operation):
    try:
        return operation(device)
    except (NotImplementedError, RuntimeError) as error:
        if not mps_unsupported(error, device):
            raise
    return operation("cpu")


def synchronize(device):
    device = torch.device(device)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
