#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work_dir=/content/drive/MyDrive/project7_flowplace
benchmark=
data_only=0
build_legalizer=0
python_bin=${PYTHON_BIN:-python}

usage() {
    cat <<'EOF'
Usage: bash scripts/setup_colab.sh [--work_dir PATH] [--benchmark NAME|all]
                                  [--data-only | --dreamplace]

Default: check the Colab PyTorch runtime and create work directories.
--benchmark  Also fetch the named ISPD 2005 design and official Perl checks.
--data-only  Fetch the official Perl checks and optional benchmark without installing Python packages.
--dreamplace Also install the optional CPU DREAMPlace legalizer from source or cache.
EOF
}

while (($#)); do
    case "$1" in
        --work_dir|--benchmark)
            if [[ -z ${2:-} || $2 == --* ]]; then
                usage >&2
                exit 2
            fi
            if [[ $1 == --work_dir ]]; then work_dir=$2; else benchmark=$2; fi
            shift 2
            ;;
        --data-only) data_only=1; shift ;;
        --dreamplace) build_legalizer=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

if ((data_only && build_legalizer)); then
    usage >&2
    exit 2
fi
if [[ $work_dir == /content/drive/MyDrive* && ! -d /content/drive/MyDrive ]]; then
    echo 'Mount Google Drive first or pass --work_dir /content/project7_flowplace.' >&2
    exit 1
fi

mkdir -p -- "$work_dir"/{data,cache,checkpoints,placements,reports,tools}
work_dir=$(cd -- "$work_dir" && pwd)

if ((!data_only)); then
    "$python_bin" -m pip install --quiet --disable-pip-version-check -r "$project_dir/requirements_colab.txt"
    "$python_bin" - <<'PY'
import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if native_bf16 else torch.float16
    print(f"GPU: {torch.cuda.get_device_name()} (training AMP: {dtype})")
else:
    dtype = torch.float32

query = torch.ones((1, 4, 8, 16), dtype=dtype, device=device, requires_grad=True)
scaled_dot_product_attention(query, query, query).float().mean().backward()
if query.grad is None or not torch.isfinite(query.grad).all().item():
    raise RuntimeError("SDPA backward produced an invalid gradient")
print(f"PyTorch {torch.__version__}, NumPy {np.__version__}, SDPA forward/backward OK on {device}")
PY
fi

if ((data_only)) || [[ -n $benchmark ]]; then
    data_args=(--work_dir "$work_dir")
    if [[ -n $benchmark ]]; then data_args+=(--benchmark "$benchmark"); fi
    "$python_bin" "$project_dir/scripts/prepare_ispd.py" "${data_args[@]}"
fi

if ((build_legalizer)); then
    PYTHON_BIN="$python_bin" bash "$project_dir/scripts/setup_dreamplace.sh" "$work_dir"
fi
printf 'Work directory: %s\n' "$work_dir"
