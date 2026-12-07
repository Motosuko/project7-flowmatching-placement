#!/usr/bin/env bash
# Called by setup_colab.sh --dreamplace on Linux (Colab).
set -euo pipefail

work_dir=${1:?Pass the project work directory}
python_bin=${PYTHON_BIN:-python}
revision=70c814b944020e1ea11a3e980d9427dcf6fc7a24  # DREAMPlace 4.2.1
pybind_revision=a2e59f0e7065404b44dfe92a28aca47ba1378dc4  # pybind11 v2.13.6
jobs=${DREAMPLACE_JOBS:-2}
local_root=${PROJECT7_LOCAL_DIR:-/content/project7_runtime}

if [[ $(uname -s) != Linux ]]; then
    echo 'The native DREAMPlace installer requires Linux.' >&2
    exit 1
fi

# Upstream decides whether to compile CUDA by querying torch.cuda.is_available().
export CUDA_VISIBLE_DEVICES=""
"$python_bin" -m pip install --quiet --disable-pip-version-check cairocffi matplotlib scipy shapely
mapfile -t build_env < <("$python_bin" - <<'PY'
import hashlib
import platform
import sys
import sysconfig
import torch

abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
env = (platform.freedesktop_os_release().get("PRETTY_NAME"), platform.machine(),
       platform.libc_ver(), sysconfig.get_config_var("SOABI"), torch.__version__, abi)
key = hashlib.sha256(repr(env).encode()).hexdigest()[:16]
print(sys.executable, abi, key, sep="\n")
PY
)
[[ ${#build_env[@]} == 3 ]]
python_path=${build_env[0]}
torch_abi=${build_env[1]}
fingerprint=${build_env[2]}

key="dreamplace-4.2.1-cpu-numpy2-pybind2136-$fingerprint"
runtime="$local_root/$key"
install="$runtime/install"
cache="$work_dir/cache/$key.tar.gz"
log="$work_dir/reports/$key.log"
mkdir -p -- "$runtime" "$work_dir/cache" "$work_dir/reports"

check_install() {
    [[ -f $install/dreamplace/Placer.py ]] && \
        "$python_bin" "$install/dreamplace/Placer.py" --help >"$runtime/import.log" 2>&1
}

if ! check_install; then
    if [[ -f $cache ]] && mkdir -p -- "$install" && \
            tar -xzf "$cache" -C "$install" && check_install; then
        echo 'Restored compatible DREAMPlace binaries from cache.'
    else
        echo "Building CPU DREAMPlace. Build log: $log"
        apt=(apt-get)
        if ((EUID != 0)); then apt=(sudo apt-get); fi
        "${apt[@]}" update -qq
        "${apt[@]}" install -y -qq --no-install-recommends \
            build-essential cmake git flex bison libboost-graph-dev libboost-regex-dev \
            libcairo2-dev zlib1g-dev pkg-config

        source="$runtime/source"
        if [[ ! -d $source/.git ]]; then
            git clone --depth 1 --branch 4.2.1 https://github.com/limbo018/DREAMPlace.git "$source"
        fi
        [[ $(git -C "$source" rev-parse HEAD) == "$revision" ]]
        # The CPU build disables Limbo's nested OpenBLAS and has no CUDA CUB requirement.
        git -C "$source" submodule update --init --depth 1 -- \
            thirdparty/Limbo thirdparty/OpenTimer thirdparty/munkres-cpp
        pybind="$source/thirdparty/pybind11"
        if [[ ! -e $pybind/.git ]]; then
            git -C "$pybind" init -q
        fi
        if [[ $(git -C "$pybind" rev-parse --verify HEAD 2>/dev/null) != "$pybind_revision" ]]; then
            git -C "$pybind" fetch -q --depth 1 https://github.com/pybind/pybind11.git "$pybind_revision"
            git -C "$pybind" checkout -q --detach FETCH_HEAD
        fi
        [[ $(git -C "$pybind" rev-parse HEAD) == "$pybind_revision" ]]
        # NumPy 2 removed string_. bytes_ is the same fixed-width byte dtype on NumPy 1 and 2.
        sed -i 's/np\.string_/np.bytes_/g' "$source/dreamplace/PlaceDB.py"

        {
            cmake -S "$source" -B "$runtime/build" \
                -DPython_EXECUTABLE="$python_path" -DCMAKE_CXX_ABI="$torch_abi" \
                -DCMAKE_INSTALL_PREFIX="$install" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 &&
            cmake --build "$runtime/build" --parallel "$jobs" &&
            cmake --install "$runtime/build"
        } >"$log" 2>&1 || { tail -n 60 "$log" >&2; exit 1; }

        if ! check_install; then
            cat "$runtime/import.log" >&2
            exit 1
        fi
        cache_part=$(mktemp "$cache.XXXXXX")
        trap 'rm -f -- "$cache_part"' EXIT
        tar -czf "$cache_part" -C "$install" .
        mv -f -- "$cache_part" "$cache"
    fi
fi
printf 'DREAMPlace entry point: %s\n' "$install/dreamplace/Placer.py"
