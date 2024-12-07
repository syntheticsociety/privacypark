import os

import numpy as np
import pandas as pd
import pytest
import ray

import torch


@pytest.fixture(scope="module")
def ray_init():
    os.environ["RAY_RUNTIME_ENV_PLUGINS"] = '[{"class": "privacypark.ray_plugins.pixi:PixiPlugin"}]'
    ray.init(ignore_reinit_error=False, num_cpus=4, num_gpus=3)
    yield
    ray.shutdown()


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
