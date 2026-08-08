#!/usr/bin/env bash
# check_cuda_envs.sh: Check CUDA and GPU package support in all pixi environments

set -uo pipefail

mapfile -t ENVIRONMENTS < <(ls -1 "$(dirname "$0")/../.pixi/envs" 2>/dev/null)
if [ ${#ENVIRONMENTS[@]} -eq 0 ]; then
    echo "No installed environments found under .pixi/envs; run 'pixi install -e <env>' first."
    exit 0
fi

# Check if any GPU environments were found
echo "===== System CUDA Check ====="
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || echo "nvidia-smi failed"
elif command -v cuda-smi &>/dev/null; then
    cuda-smi || echo "cuda-smi failed"
else
    echo "No system CUDA tool found (nvidia-smi/cuda-smi)"
fi

# Check each environment for GPU support
for env in "${ENVIRONMENTS[@]}"; do
    printf "\n===== Environment: %s =====\n" "$env"

    pixi run --frozen -e "$env" python -c '
import importlib.util
import importlib.metadata

# ANSI color codes
GREEN = "\033[32m"
RED = "\033[31m"
GREY = "\033[90m"
RESET = "\033[0m"

def check_package_gpu(pkg_name, gpu_check_func):
    if not importlib.util.find_spec(pkg_name):
        return f"{RED}✗ {pkg_name}{RESET}"
    
    try:
        result = gpu_check_func()
        status = "✓" if result else "✗"
        color = GREEN if result else RED
        return f"{color}{status} {pkg_name}{RESET}"
    except Exception:
        return f"{RED}✗ {pkg_name}{RESET}"

def check_torch():
    import torch
    return torch.cuda.is_available()

def check_jax():
    import jax
    return len([d for d in jax.devices() if d.platform == "gpu"]) > 0

# Python GPU availability checks
results = []
results.append(check_package_gpu("torch", check_torch))
results.append(check_package_gpu("jax", check_jax))
print("Packages detected with GPU support:", " ".join(results))

# Additional GPU packages
gpu_packages = ["cupy", "jax",  "numba", "numpy", "tensorflow", "torch", "triton"]
package_results = []

for pkg in gpu_packages:
    if importlib.util.find_spec(pkg):
        try:
            version = importlib.metadata.version(pkg)
            package_results.append(f"{GREEN}{pkg} ({version}){RESET}")
        except importlib.metadata.PackageNotFoundError:
            package_results.append(f"{GREEN}{pkg} (n/a){RESET}")
    else:
        package_results.append(f"{GREY}{pkg} (n/a){RESET}")

print("Additional GPU packages:", ", ".join(package_results))
' || echo "Could not inspect this environment (not installed, or not available on this platform)."

done