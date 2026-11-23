"""Paired crossed bootstrap on ID-by-stimulus cells using identical CPU/CUDA draws."""
import time
import threading
import subprocess
import numpy as np


def reduce_draws(xp, values, counts, stim, ids):
    # Each matrix product expands all stimulus multiplicities for one arm/contrast.
    numer = values @ stim.T
    denom = counts @ stim.T
    avg = numer / xp.where(denom > 0, denom, 1.)
    multiplicity = ids * (denom > 0)
    weight = multiplicity.sum(axis=0)
    return (avg * multiplicity).sum(axis=0) / xp.where(weight > 0, weight, 1.), weight


class BootstrapDevice:
    def __init__(self, enabled, cfg):
        self.cfg = cfg
        self.torch = None
        self.choices = {}
        self.receipt = {"cuda_initialized": False, "h100_detected": None, "benchmarks": [],
                        "scientific_cuda_calls": 0, "production_cuda_calls": 0, "cpu_calls": 0,
                        "full_job_speedup": None, "status": "cpu_requested"}
        if enabled:
            try:
                started = time.perf_counter()
                import torch
                if not torch.cuda.is_available():
                    self.receipt["status"] = "cuda_unavailable"
                    return
                torch.cuda.init()
                self.torch = torch
                name = torch.cuda.get_device_name()
                self.receipt.update(cuda_initialized=True, device=name, h100_detected="H100" in name.upper(),
                                    init_wall_s=time.perf_counter()-started, status="ready")
            except (ImportError, OSError, RuntimeError) as error:
                self.receipt["status"] = type(error).__name__

    def start_sampling(self):
        self.stop_event = threading.Event()
        self.sampler = None
        if self.torch is None:
            return
        samples = self.receipt["driver_samples"] = {"samples":0, "peak_device_utilization_pct":None,
                                                     "peak_device_memory_mib":None, "scope":"whole device"}
        def sample():
            while not self.stop_event.is_set():
                try:
                    measurement = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2, check=True)
                    util, memory = map(int,measurement.stdout.strip().split(","))
                    samples["samples"] += 1
                    samples["peak_device_utilization_pct"] = max(util,samples["peak_device_utilization_pct"] or 0)
                    samples["peak_device_memory_mib"] = max(memory,samples["peak_device_memory_mib"] or 0)
                except (OSError, ValueError, subprocess.SubprocessError):
                    return
                self.stop_event.wait(1.)
        self.sampler = threading.Thread(target=sample, daemon=True)
        self.sampler.start()

    def stop_sampling(self):
        self.stop_event.set()
        if self.sampler is not None:
            self.sampler.join(3)

    def gpu(self, arrays):
        t = self.torch
        start = time.perf_counter()
        gpu = [t.as_tensor(a, dtype=t.float64, device="cuda") for a in arrays]
        t.cuda.synchronize()
        copied = time.perf_counter()
        events = [t.cuda.Event(enable_timing=True) for _ in range(2)]
        events[0].record()
        result = reduce_draws(t, *gpu)
        events[1].record()
        t.cuda.synchronize()
        kernel_end = time.perf_counter()
        answer = [a.cpu().numpy() for a in result]
        t.cuda.synchronize()
        end = time.perf_counter()
        self.receipt["scientific_cuda_calls"] += 1
        return answer, {"upload_s": copied-start, "kernel_s": events[0].elapsed_time(events[1])/1000.,
                        "download_s": end-kernel_end, "gpu_end_to_end_s": end-start,
                        "peak_torch_bytes": t.cuda.max_memory_allocated()}

    def run(self, values, counts, stim, ids):
        args = (values, counts, stim, ids)
        shape = tuple(values.shape) + (len(stim),)
        # One paired benchmark per geometry class, avoiding repeated device trials for small strata.
        key = tuple(int(np.floor(np.log2(max(1, n)))) for n in shape)
        if self.torch is not None and self.choices.get(key, True):
            try:
                output, timing = self.gpu(args)
                if key in self.choices:
                    self.receipt["production_cuda_calls"] += 1
                    return output
                start = time.perf_counter()
                cpu = reduce_draws(np, *args)
                cpu_s = time.perf_counter()-start
                agree = all(np.allclose(a, b, atol=self.cfg["gpu_atol"], rtol=self.cfg["gpu_rtol"]) for a,b in zip(cpu, output))
                fast = agree and timing["gpu_end_to_end_s"] < cpu_s
                self.choices[key] = fast
                self.receipt["benchmarks"].append(timing | {"shape": list(shape), "cpu_s": cpu_s,
                    "max_abs_error": float(np.max(np.abs(cpu[0]-output[0]))), "parity": agree,
                    "operation_speedup": cpu_s/timing["gpu_end_to_end_s"], "selected": "cuda" if fast else "cpu"})
                if fast:
                    self.receipt["production_cuda_calls"] += 1
                return output if fast else cpu
            except (RuntimeError, OSError, ValueError) as error:
                self.receipt["status"] = "cuda_operation_failed_" + type(error).__name__
                self.torch = None
        self.receipt["cpu_calls"] += 1
        return reduce_draws(np, *args)


def crossed(table, field, gains, cfg, device):
    ids, i = np.unique(table.participant_id, return_inverse=True)
    stimuli, j = np.unique(table[field], return_inverse=True)
    if len(ids) < 5 or len(stimuli) < 2:
        return {"status": "insufficient_clusters", "valid_draws": 0}
    counts = np.zeros((len(ids),len(stimuli)))
    sums = np.zeros_like(counts)
    np.add.at(sums,(i,j),gains)
    np.add.at(counts,(i,j),1.)
    rng = np.random.default_rng(cfg["seed"])
    draws = cfg["bootstrap_draws"]
    a = rng.multinomial(len(stimuli), np.full(len(stimuli),1/len(stimuli)), size=draws).astype(float)
    b = rng.multinomial(len(ids), np.full(len(ids),1/len(ids)), size=draws).T.astype(float)
    result, weight = device.run(sums, counts, a, b)
    valid = result[weight>0]
    return {"valid_draws": len(valid), "ids":len(ids), "stimuli":len(stimuli),
            "ci95": np.quantile(valid,[.025,.975]).tolist() if len(valid) >= .95*draws else None}
