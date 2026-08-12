#!/usr/bin/env bash
# check_gpu_support.sh: report torch BLAS backend, CUDA version and GPU arch list
# for every installed pixi environment. Environments without torch are reported as such.

set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
mapfile -t ENVIRONMENTS < <(ls -1 .pixi/envs 2>/dev/null)
if [ ${#ENVIRONMENTS[@]} -eq 0 ]; then
    echo "No installed environments found under .pixi/envs; run 'pixi install -e <env>' first."
    exit 0
fi

printf "%-30s %-10s %-22s %-6s %s\n" ENV BLAS TORCH CUDA "ARCH LIST"
for env in "${ENVIRONMENTS[@]}"; do
    out=$(timeout 200 pixi run --frozen -e "$env" python -c '
import re, torch
config = torch.__config__.show()
blas = re.search(r"BLAS_INFO=(\w+)", config)
mkl = re.search(r"Math Kernel Library Version ([0-9.]+)", config)
print(
    (blas.group(1) if blas else "?") + (" " + mkl.group(1) if mkl else ""),
    torch.__version__,
    torch.version.cuda or "-",
    ",".join(a.replace("sm_", "") for a in torch.cuda.get_arch_list()) or "-",
    sep="\t",
)' 2>/dev/null | tail -1)
    if [ -z "$out" ]; then
        printf "%-30s %s\n" "$env" "no torch (or environment not installed)"
    else
        IFS=$'\t' read -r blas torch cuda archs <<<"$out"
        printf "%-30s %-10s %-22s %-6s %s\n" "$env" "$blas" "$torch" "$cuda" "$archs"
    fi
done
