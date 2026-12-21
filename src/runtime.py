"""Configure both ONNX models consistently on CPU, CUDA or Windows DirectML."""

import os

import onnxruntime as ort


def create_session(path: str, prefer_gpu: bool):
    options = ort.SessionOptions()
    # Small pools keep both networks responsive on a laptop. Respect restricted
    # CPU sets and avoid allocating a worker per core on large machines.
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    options.intra_op_num_threads = min(4, cpus or 2)
    available = ort.get_available_providers()
    providers = [
        p
        for p in ("CUDAExecutionProvider", "DmlExecutionProvider")
        if prefer_gpu and p in available
    ]
    if "DmlExecutionProvider" in providers:
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(
        path, sess_options=options, providers=providers + ["CPUExecutionProvider"]
    )
