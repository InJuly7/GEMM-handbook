#!/bin/bash
# Pinned archives extracted under sg/ and lightop/ in a fresh directory.
set -eo pipefail
source /opt/dtk/env.sh
export HIP_VISIBLE_DEVICES=${DEVICE:-6} PYTORCH_ROCM_ARCH=gfx938
export PYTHONPATH=$PWD/lightop/python:$PWD/sg/python:$PYTHONPATH
export SGLANG_JIT_CACHE_DIR=$PWD/jit
mkdir -p upstream
hy-smi -d "$HIP_VISIBLE_DEVICES" |tee -a upstream/status.log |awk -v d="$HIP_VISIBLE_DEVICES" '$1==d&&$6=="0%"&&$7+0==0{ok=1}END{exit !ok}'
(cd lightop && sha256sum -c ../lightop.sha) |gzip >upstream/check.gz
sha256sum lightop.sha lightop/python/lightop/*.so sg/python/sglang/kernels/jit/{csrc/deepseek_v4/topk_v2.cuh,include/sgl_kernel/deepseek_v4/topk_impl.cuh} sg/python/sglang/kernels/ops/attention/dsv4/topk.py sg/python/sglang/srt/layers/attention/dsa/{dsa_indexer,dsa_topk_backend}.py sg/test/srt/test_topk_v2.py >upstream/source.sha
python -m pytest -v sg/test/srt/test_topk_v2.py >upstream/tests.log 2>&1
python tools/jit.py >upstream/jit.log 2>&1
find jit -name '*.so' -exec sha256sum {} + >>upstream/source.sha
