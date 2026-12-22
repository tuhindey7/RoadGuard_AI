"""The laptop launcher should refuse CPU fallback and resume only its own training runs."""

import sys
from types import SimpleNamespace

import pytest

from training.gtx1650 import device, training_args


def test_gpu_required(monkeypatch):
    cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, "torchvision", SimpleNamespace())
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        device()
    cuda.is_available = lambda: True
    cuda.device_count = lambda: 1
    cuda.get_device_name = lambda _: "unrelated device"
    with pytest.raises(RuntimeError, match="No GTX 1650"):
        device()


def test_select_gpu_and_low_memory(monkeypatch):
    calls = []
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 2,
        get_device_name=lambda i: ["other", "NVIDIA GeForce GTX 1650"][i],
        synchronize=lambda i: calls.append(i),
        mem_get_info=lambda _: (2 * 2**30, 4 * 2**30),
    )
    torch = SimpleNamespace(
        cuda=cuda,
        version=SimpleNamespace(cuda="12.6"),
        tensor=lambda _, device: device,
        ones=lambda _, device: device,
    )
    vision = SimpleNamespace(ops=SimpleNamespace(nms=lambda *args: calls.append(args)))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torchvision", vision)
    assert device() == (1, 2)
    assert calls == [("cuda:1", "cuda:1", 0.5), 1]


def test_gpu_resume_and_complete(tmp_path):
    def plan():
        return training_args(tmp_path, tmp_path / "seed.pt", 0, 4)

    first, args = plan()
    assert args[args.index("--device") + 1] == 0
    assert args[args.index("--batch") + 1] == 4
    assert "--weights" in args and "--resume" not in args
    first.mkdir(parents=True)
    active, _ = plan()
    assert active != first
    (active / "weights").mkdir(parents=True)
    last = active / "weights/last.pt"
    last.touch()
    results = active / "results.csv"
    results.write_text("epoch,time\n1,22\n")
    assert plan()[1][-2:] == ["--resume", last]
    results.write_text("epoch,time\n1,22\n2,45\n3,67\n")
    assert plan() == (active, [])
