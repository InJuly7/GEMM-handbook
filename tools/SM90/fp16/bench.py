import ctypes as ct
import json
import statistics
import torch
from humming.layer import HummingLayer
from humming.kernel.humming import HummingKernel
from humming.schema.humming import is_humming_schema_compatible

M, N, K = 4096, 8192, 8192
lib = ct.CDLL("./bridge.so")
for function in (lib.project, lib.reference, lib.inputs):
    function.restype = None
assert lib.setup() == 0
assert torch.cuda.current_stream().cuda_stream == 0
print(torch.cuda.get_device_properties(0), torch.__version__, torch.version.cuda)
print("M N K", M, N, K, "dtype fp16, FP32 reference, 5 warmups, 7 batches of 3, 3 rounds")
compute = dict(gemm_type="dense", use_f16_accum=True)

def ptr(t):
    return ct.c_void_p(t.data_ptr())

def samples(run):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
    for _ in range(5):
        run()
    events[0].record()
    for event in events[1:]:
        for _ in range(3):
            run()
        event.record()
    events[-1].synchronize()
    return [x.elapsed_time(y) / 3 for x, y in zip(events, events[1:])]

def validate(c, ref, exact):
    diff = c.double() - ref
    finite = torch.isfinite(diff).sum().item()
    rel = (torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(ref.double())).item()
    result = dict(count=c.numel(), nonfinite=c.numel()-finite, max_abs=diff.abs().max().item(), rel_L2=rel)
    print(result)
    assert finite == M*N and rel <= (0 if exact else 0.02)
    return result

@torch.no_grad()
def benchmark(exact):
    a, b, c = [torch.empty(shape, device="cuda", dtype=torch.float16)
               for shape in ((M,K), (K,N), (M,N))]
    ref = torch.empty_like(c, dtype=torch.float32)
    lib.inputs(ptr(a), ptr(b), int(exact))
    lib.reference(ptr(a), ptr(b), ptr(ref))
    layer = HummingLayer(N, K, {"dtype": "float16"}, torch_dtype=torch.float16).cuda()
    print("Upstream schema compatible:", is_humming_schema_compatible(layer.input_schema, layer.weight_schema, torch.float16))
    # Preserve every FP16 bit in the prepacked K axis. Humming expects W[N,K].
    layer.weight.copy_(b.T.contiguous().view(torch.int32))
    layer.weight_scale.fill_(1.)
    assert torch.equal(layer.weight.view(torch.float16), b.T)
    layer.transform()
    print(layer.humming_config)
    print("Compute", compute)
    _, _, tuning = HummingKernel._resolve_configs(layer.humming_config.to_str(), json.dumps(compute), None, a.device)
    print("Tuning", [entry for entry in tuning if entry[0] <= M < entry[1]] if isinstance(tuning, list) else tuning)
    args = ptr(a), ptr(b), ptr(c)
    def blas():
        if lib.blas(*args) != 0:
            raise RuntimeError("cublasGemmEx failed")
    def humming():
        output = layer(a, outputs=c, compute_config=compute)
        assert output.data_ptr() == c.data_ptr()
    runs = dict(LeetCUDA=lambda: lib.project(*args), cuBLAS=blas, Humming_experimental=humming)
    results = {}
    for name, run in runs.items():
        print("Validating", name)
        c.fill_(float("nan"))
        run()
        results[name] = dict(validation=validate(c, ref, exact), ms=[])
    for i in range(3):
        for name in (list(runs) if i != 1 else list(reversed(runs))):
            timings = samples(runs[name])
            results[name]["ms"].extend(timings)
            print(i+1, name, [round(t,6) for t in timings])
    for name, result in results.items():
        median = statistics.median(result["ms"])
        result.update(median_ms=median, TFLOPS=2*M*N*K/(median*1e9))
        print(name, "median_ms", round(median,6), "TFLOPS", round(result["TFLOPS"],3))
    return results

data = {}
for kind in ("integer", "uniform"):
    print(kind)
    data[kind] = benchmark(kind == "integer")
assert lib.finish() == 0
with open("results.json", "w") as out:
    json.dump(data, out, indent=2)
