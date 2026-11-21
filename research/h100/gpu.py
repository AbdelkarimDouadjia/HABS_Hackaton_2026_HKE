"""Bounded research-relevant CUDA parity on synthetic data."""
import json
import re
import subprocess
import time

import numpy as np


def diagnose():
    receipt = {"cuda_available": None, "h100_detected": False, "cuda_fit_agrees": False,
               "cuda_initialization_succeeded": False, "synchronized": False,
               "training_accelerated": False}
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=6, check=True)
        lines = [line.strip() for line in driver.stdout.splitlines()[:8]]
        receipt["driver_visible"] = True
        receipt["nvidia_devices"] = [line for line in lines if re.fullmatch(r"[A-Za-z0-9 .,+_-]{1,120}", line)]
    except (subprocess.SubprocessError, OSError):
        receipt["driver_visible"] = False
    try:
        import torch
        receipt["torch_version"] = str(torch.__version__)
        receipt["cuda_runtime"] = torch.version.cuda
        receipt["cuda_available"] = bool(torch.cuda.is_available())
        if not receipt["cuda_available"]:
            return receipt | {"status": "cuda_unavailable"}
        torch.cuda.init()
        receipt["cuda_initialization_succeeded"] = True
        device = torch.cuda.get_device_properties(0)
        receipt["gpu_name"] = device.name
        receipt["gpu_memory_bytes"] = device.total_memory
        receipt["h100_detected"] = bool(re.search(r"\bH100\b", device.name, re.I))
        rng = np.random.default_rng(301121)
        x, y, q = rng.normal(size=(128, 12)), rng.normal(size=(128, 3)), rng.normal(size=(48, 12))
        reference = q @ np.linalg.solve(x.T @ x + 20 * np.eye(12), x.T @ y)
        t = time.perf_counter()
        x, y, q = (torch.as_tensor(array, device="cuda:0", dtype=torch.float64) for array in (x, y, q))
        result = q @ torch.linalg.solve(x.T @ x + 20 * torch.eye(12, device=x.device, dtype=x.dtype), x.T @ y)
        torch.cuda.synchronize(0)
        receipt["synchronized"] = True
        receipt["operation_seconds"] = round(time.perf_counter() - t, 5)
        result = result.cpu().numpy()
        receipt["max_absolute_error"] = float(np.max(np.abs(result - reference)))
        receipt["cuda_fit_agrees"] = bool(np.allclose(result, reference, atol=1e-10, rtol=1e-9))
        return receipt | {"status": "computed" if receipt["cuda_fit_agrees"] else "parity_failed"}
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        return receipt | {"status": "diagnostic_failed", "error_type": type(error).__name__}


if __name__ == "__main__":
    print(json.dumps(diagnose(), allow_nan=False))
