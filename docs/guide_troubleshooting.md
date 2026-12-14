
## Troubleshooting

- **CUDA Issues:** If you encounter CUDA errors, check the compatibility of PyTorch/TensorFlow with your CUDA version
  and test that the CUDA version is correctly installed. You can test CUDA with the following command:
  ```bash
  pixi run -e env-rap python -c "import torch; print(torch.cuda.is_available())"
  ```
- **PyKeOps:** If you encounter compilation issues with PyKeOps using synthcity, ensure you have
  `nvidia-cuda-toolkit` installed and try running the following commands to compile PyKeOps kernels for all your CUDA
  devices:
  ```bash
  pixi run -e env-synthcity synthcity-compile-pykeops
  pixi run -e env-synthcity synthcity-test-pykeops
  ```

- **TabPFN:** TabPFN requires access to the model. Follow the [How to run TabPFN guide](guide_how_to_run_TabPFN.md) to setup PrivacyPark with TabPFN.
