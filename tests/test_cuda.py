import os

import ray
import torch

from tests.fixtures import ray_init  # noqa: F401


def test_cuda(ray_init):
    assert torch.cuda.is_available() is True
    assert torch.cuda.device_count() == 3


def test_cuda_over_ray(ray_init):
    @ray.remote(num_gpus=1)
    def test():
        print("GPU IDs: {}".format(ray.get_runtime_context().get_accelerator_ids()["GPU"]))
        print("CUDA_VISIBLE_DEVICES: {}".format(os.environ["CUDA_VISIBLE_DEVICES"]))
        return torch.cuda.is_available(), torch.cuda.current_device()

    cuda_is_available, cuda_device = ray.get(test.remote())
    assert cuda_is_available is True
    assert cuda_device == 0


def test_intensive(ray_init):
    @ray.remote(num_gpus=1)
    def test():
        print("GPU IDs: {}".format(ray.get_runtime_context().get_accelerator_ids()["GPU"]))
        print("CUDA_VISIBLE_DEVICES: {}".format(os.environ["CUDA_VISIBLE_DEVICES"]))
        # Intensive computation on GPU
        a = torch.rand(10000, 10000, device="cuda")
        b = torch.rand(10000, 10000, device="cuda")
        c = torch.matmul(a, b)
        return c.size() == (10000, 10000)

    results = ray.get([test.remote() for _ in range(4)])
    assert all(results)
