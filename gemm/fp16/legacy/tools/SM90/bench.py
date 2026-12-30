"""Measure fixed-shape FP16 kernels. Run with tools/SM90/run.sh in a scratch directory."""

from pathlib import Path
import ctypes as ct
import gzip
import json
import os
import shutil
from statistics import median
import subprocess
import sys

import torch
from humming.layer import HummingLayer
from humming.kernel.humming import HummingKernel
from variants import BRIDGE, TARGET, variants

M, N, K = 4096, 8192, 8192
OUT = Path(os.environ.get("OUT", "codex-output/humming-steps"))
COMPUTE = dict(gemm_type="dense", use_f16_accum=True)
SPECS = BRIDGE | variants()


def ptr(t):
    return ct.c_void_p(t.data_ptr())


def load(name):
    lib = ct.CDLL(str(OUT / "src" / name / "entry.so"))
    for f in [lib.inputs, lib.reference, lib.project, lib.setup]:
        f.restype = None
    lib.setup()
    return lib


def samples(run):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
    for _ in range(5):
        run()
    events[0].record()
    for ev in events[1:]:
        for _ in range(3):
            run()
        ev.record()
    events[-1].synchronize()
    return [u.elapsed_time(v) / 3 for u, v in zip(events, events[1:])]


def validate(c, ref, exact):
    diff = c.double() - ref
    rel = (
        torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(ref.double())
    ).item()
    maximum = diff.abs().max().item()
    bad = (~torch.isfinite(diff)).sum().item()
    checks = dict(count=c.numel(), nonfinite=bad, rel_L2=rel, max_abs=maximum)
    assert (
        c.numel() == M * N and bad == 0 and (maximum == 0 if exact else rel <= 0.02)
    ), checks
    return checks


def save_source(name, layer, cfg):
    ids = HummingKernel.prepare_kernels(layer.humming_config.to_str(), COMPUTE, cfg, 0)
    kernel = HummingKernel._id2kernel[ids[2].item()]
    path = Path(kernel.kernel_filename).parent
    folder = OUT / "src" / name
    folder.mkdir(parents=True, exist_ok=True)
    for f in [
        "kernel.cu",
        "cmdline.json",
        "kernel.cubin",
        "stderr.log",
        "signature.txt",
    ]:
        shutil.copyfile(path / f, folder / f)
    with gzip.open(folder / "sass.gz", "wb") as f:
        f.write(
            subprocess.check_output(["cuobjdump", "-sass", str(path / "kernel.cubin")])
        )
    (folder / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return ids[2].item()


def make_layer(b):
    layer = HummingLayer(N, K, {"dtype": "float16"}, torch_dtype=torch.float16).cuda()
    layer.weight.copy_(b.T.contiguous().view(torch.int32))
    layer.weight_scale.fill_(1.0)
    layer.transform()
    flat = layer.weight.view(torch.float16).view(K // 8, N, 8)
    assert torch.equal(flat, b.view(K // 8, 8, N).transpose(1, 2))
    return layer


@torch.no_grad()
def main(tag, names):
    gpu = torch.cuda.get_device_properties(0)
    print(gpu, torch.__version__, torch.version.cuda)
    assert (
        gpu.multi_processor_count == 78
        and gpu.major == 9
        and torch.cuda.current_stream().cuda_stream == 0
    )
    libs = {n: load(n) for n in BRIDGE}
    lib = libs["register_reuse"]
    a, b, c = [
        torch.empty(shape, device="cuda", dtype=torch.half)
        for shape in [(M, K), (K, N), (M, N)]
    ]
    ref = torch.empty_like(c, dtype=torch.float32)
    profiling = tag == "profile"
    results = {}
    for case in ["uniform"] if profiling else ["integer", "uniform"]:
        exact = case == "integer"
        lib.inputs(ptr(a), ptr(b), int(exact))
        lib.reference(ptr(a), ptr(b), ptr(ref))
        layer = make_layer(b)
        _, _, choices = HummingKernel._resolve_configs(
            layer.humming_config.to_str(), COMPUTE, None, 0
        )
        (chosen,) = [cfg for lo, hi, cfg in choices if lo <= M < hi]
        assert chosen == TARGET, chosen
        print(case, chosen)
        # Time the two layout copies with preallocated tensors, independent of JIT and layer setup.
        bt = torch.empty_like(b.T, memory_format=torch.contiguous_format)
        packed = torch.empty((K // 8, N, 8), device="cuda", dtype=torch.float16)

        def pack():
            bt.copy_(b.T)
            packed.copy_(bt.view(N, K // 8, 8).transpose(0, 1))

        if not profiling:
            results[case] = {"pack": samples(pack)}
            assert torch.equal(packed, layer.weight.view(torch.float16).view_as(packed))
        runs = {}
        plain_args = ptr(a), ptr(b), ptr(c)
        flat_args = ptr(a), ptr(layer.weight), ptr(c)
        for name in names:
            cfg = SPECS[name][2]
            if cfg is None:
                args = (
                    flat_args
                    if name in ("flat_weight", "persistent", "prefetch_256")
                    else plain_args
                )

                def run(fn=libs[name].project, args=args):
                    fn(*args)
            else:
                # The final timing uses the actual interval dispatch with no tuning override.
                tuning = None if name == "humming" else cfg

                def run(override=tuning):
                    output = layer(
                        a, outputs=c, compute_config=COMPUTE, tuning_config=override
                    )
                    assert output.data_ptr() == c.data_ptr()

            runs[name] = run
            c.fill_(float("nan"))
            run()
            checks = validate(c, ref, exact)
            if tag == "r1" and exact and cfg is not None:
                kid = save_source(name, layer, cfg)
                if name == "humming":
                    table = HummingKernel.prepare_kernels(
                        layer.humming_config.to_str(), COMPUTE, None, 0
                    )
                    (match,) = [
                        r for r in table.view(-1, 4).tolist() if r[0] <= M < r[1]
                    ]
                    assert match[2] == kid and match[3] == 78, match
            if not profiling:
                results[case][name] = checks
            print("PASS", case, name, checks)
        if profiling:
            assert len(names) == 1
            run = runs[names[0]]
            for _ in range(5):
                run()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            run()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return
        for name, run in runs.items():
            ms = samples(run)
            results[case][name]["ms"] = ms
            print("TIME", case, name, median(ms))
        if "humming" in runs:

            def repack_and_run():
                bt.copy_(b.T)
                layer.weight.view(torch.float16).view_as(packed).copy_(
                    bt.view(N, K // 8, 8).transpose(0, 1)
                )
                runs["humming"]()

            c.fill_(float("nan"))
            repack_and_run()
            results[case]["repacked"] = validate(c, ref, exact) | dict(
                ms=samples(repack_and_run)
            )
    (OUT / f"{tag}.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    tag = sys.argv[1]
    names = sys.argv[2:] or list(SPECS)
    if tag == "r2":
        names.reverse()
    main(tag, names)
