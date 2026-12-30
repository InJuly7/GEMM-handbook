"""Run the selected Humming specialization with an optional in-register B transform."""
import json
import shutil
import sys
from pathlib import Path

import torch
from humming.jit.compiler import NVRTCCompiler
from humming.kernel.humming import HummingKernel
from humming.layer import HummingLayer
from humming.ops.launcher import launch_kernel

M, N, K = 4096, 8192, 8192
OUT = Path("codex-output/mxfp4")
KERNELS = Path(__file__).resolve().parents[1] / "kernels"


def build(layer, name):
    cfg = dict(gemm_type="dense", use_f16_accum=False)
    base, compute, choices = HummingKernel._resolve_configs(layer.humming_config.to_str(), cfg, None, 0)
    tuning = next(t for lo, hi, t in choices if lo <= M < hi)
    args = base | compute | tuning
    sms = args.pop("num_sms", 0)

    class Experiment(HummingKernel):
        def prepare(self):
            source = (KERNELS / f"{name}.cu").read_text()
            # Load upstream helpers once. Only replace the WGMMA E4M3 call.
            self.code = """
#define fused_dequant_for_mxfp4 original_mxfp4
#include <humming/datatype/dequant_fused.cuh>
#undef fused_dequant_for_mxfp4
#define HUMMING_EMBED
""" + source + """
template <class T, unsigned Count, bool RS>
CUDA_INLINE void fused_dequant_for_mxfp4(const unsigned *q, unsigned *r, unsigned *s) {
    static_assert(std::is_same<T, Float8E4M3>::value && Count == 2 && RS);
    decode(q, r, s[0]);
}
""" + self.code
            super().prepare()

    # KernelRuntime keys its process cache by class name and tuning arguments.
    Experiment.__name__ = f"Experiment_{name}"
    obj = (HummingKernel if name == "original" else Experiment)(**args)
    path = Path(obj.kernel_filename).parent
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    for file in ("kernel.cu", "kernel.cubin", "cmdline.json"):
        shutil.copyfile(path / file, dest / file)
    (dest / "config.txt").write_text(str(args))
    print(name, path, tuning, flush=True)
    return torch.tensor([0, 1 << 30, obj.kernel_id, sms], dtype=torch.int64)


def inputs(mixed):
    torch.manual_seed(1729)
    layer = HummingLayer(N, K, dict(dtype="float4e2m1", group_size=32, scale_dtype="float8e8m0"),
                         dict(dtype="float8e4m3"), torch_dtype=torch.float16).cuda()
    q = torch.randint(16 if mixed else 2, (N, K), dtype=torch.int32, device="cuda")
    if not mixed:
        q = q * 8 + 2
    raw = torch.randint(116 if mixed else 127, 128, (N, K // 32), device="cuda", dtype=torch.uint8)
    packed = (q.view(N, -1, 8) << (4 * torch.arange(8, device="cuda", dtype=torch.int32))).sum(-1, dtype=torch.int32)
    layer.weight.copy_(packed.view_as(layer.weight))
    layer.weight_scale.view(torch.uint8).copy_(raw.view_as(layer.weight_scale))
    layer.transform()
    a = (torch.rand(M, K, device="cuda") * 2 - 1)
    a = (a if mixed else a.sign()).to(torch.float8_e4m3fn)
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device="cuda")
    b = lut[q & 7] * (1 - (q >> 3) * 2)
    b.view(N, -1, 32).mul_(torch.exp2(raw.float() - 127).unsqueeze(-1))
    return layer, a, a.float() @ b.T


def run(layer, a, ref, configs, mixed, profile, golden):
    out = torch.empty_like(ref, dtype=torch.float16)
    params = dict(configs=configs, inputs=a, weight=layer.weight, weight_scale=layer.weight_scale,
                  weight_scale_2=layer.weight_scale_2, input_scale=torch.ones(M, 1, device="cuda"),
                  outputs=out, locks=torch.empty(0, dtype=torch.int32, device="cuda"))

    def check():
        err = (out.float() - ref).abs()
        maximum = err.max().item()
        rel = (err.norm() / ref.norm()).item()
        print("max_abs", maximum, "rel_l2", rel, flush=True)
        if not (rel <= (0.003 if mixed else 0.) and maximum <= (2.0 if mixed else 0.)):
            raise ValueError("FP32 reference mismatch")
        if not torch.equal(golden.view(torch.int16), out.view(torch.int16)):
            raise ValueError("Humming bit mismatch")
        return dict(max_abs=maximum, rel_l2=rel, exact=True)

    out.fill_(float("nan"))
    launch_kernel(**params)
    if golden is None:
        golden = out.clone()
    before = check()
    for _ in range(4):
        launch_kernel(**params)
    if profile:
        launch_kernel(**params)
        torch.cuda.synchronize()
        return
    events = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
    for i in range(7):
        events[i].record()
        for _ in range(3):
            launch_kernel(**params)
    events[-1].record()
    torch.cuda.synchronize()
    us = [x.elapsed_time(y) * 1000 / 3 for x, y in zip(events, events[1:])]
    return dict(before=before, after=check(), us=us), golden


if __name__ == "__main__":
    tag, *names = sys.argv[1:]
    torch.backends.cuda.matmul.allow_tf32 = False
    profile = tag == "profile"
    flags = NVRTCCompiler.get_flags
    NVRTCCompiler.get_flags = staticmethod(lambda *args: [*flags(*args), "-lineinfo"])
    configs = {}
    for case in (["mixed"] if profile else ["unit", "mixed"]):
        layer, a, ref = inputs(case == "mixed")
        golden = None
        if not profile and names[0] != "original":
            # Reference is always launched outside timed ranges.
            if "original" not in configs:
                configs["original"] = build(layer, "original")
            _, golden = run(layer, a, ref, configs["original"], case == "mixed", False, None)
        for name in names:
            if name not in configs:
                candidate = build(layer, name)
                if any(candidate[2] == v[2] for v in configs.values()):
                    raise RuntimeError("JIT reused a kernel ID")
                configs[name] = candidate
            result = run(layer, a, ref, configs[name], case == "mixed", profile, golden)
            if not profile:
                result, golden = result
                print(name, case, result["us"], flush=True)
                (OUT / name / f"gemm-{tag}-{case}.json").write_text(json.dumps(result))
