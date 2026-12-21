"""Configure both ONNX models consistently on CPU, CUDA or Windows DirectML."""

import onnxruntime as ort


def create_session(path: str, prefer_gpu: bool):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    available = ort.get_available_providers()
    providers = [
        p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if prefer_gpu and p in available
    ]
    if "DmlExecutionProvider" in providers:
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(
        path, sess_options=options, providers=providers + ["CPUExecutionProvider"]
    )
