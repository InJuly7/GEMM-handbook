#!/usr/bin/env bash
# Run in a fresh scratch directory containing shared/, humming/ and these benchmark files.
set -euo pipefail
export PYTHONPATH="$PWD/experiment:$PWD/deps:$PWD"
export XDG_CACHE_HOME=$PWD/cache
export HUMMING_CACHE_DIR=$PWD/cache/humming
mkdir -p experiment
test ! -e experiment/humming
cp -r humming experiment/
sed -i 's/assert self.b_dtype.num_bits <= 8$/assert self.b_dtype.num_bits <= 8 or self.b_dtype == self.a_dtype == dtypes.float16/' experiment/humming/kernel/humming.py
diff -u humming/kernel/humming.py experiment/humming/kernel/humming.py || test "$?" = 1
sha256sum bridge.cu shared/{main.cu,benchmark.hpp,cublas.cu,launch.hpp,instructions.hpp,pipeline/leetcuda_hgemm.hpp} > hashes.txt
nvcc -DFP16_SCRATCH -std=c++17 -O3 -lineinfo -arch=sm_90 -DHGEMM_leetcuda_hgemm -Xcompiler -fPIC --shared bridge.cu shared/cublas.cu -lcublas -o bridge.so
nvidia-smi --query-gpu=timestamp,name,driver_version,memory.used,utilization.gpu --format=csv
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,index,name,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used --format=csv -lms 100 > gpu.csv &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
python -P -u bench.py
