"""Fixed H20 FP16 ablations using the existing Humming kernels and data."""

import json
import os
import sys
from pathlib import Path
from statistics import median

import torch
import bench
from bench import M, N, K, COMPUTE, ptr

OUT = Path(os.environ.get("SHAPE_OUT", "codex-output/h20-shape"))
base = bench.SPECS["square_stream"][2]
CONFIGS = {
    "square_stream": base,
    "split_wait": base | dict(wgmma_split_issue_wait=True),
    "tma_a": base
    | dict(
        use_tma=True, use_tma_a=True, use_tma_b=False, use_tma_c=False, use_tma_bs=False
    ),
    "long_k": base | dict(block_shape=(128, 128, 64), warp_shape=(64, 32, 64)),
    "raster8": base | dict(raster_group_m=8),
    "thin_stream": bench.SPECS["thin_stream"][2],
}


def time_series(runs, trial):
    # Interleave complete 3-launch batches. The CUDA events for each belong to the same stream.
    order = list(runs)
    shift = (trial // 2) % len(order)
    order = order[shift:] + order[:shift]
    if trial % 2:
        order.reverse()
    for _ in range(5):
        for key in order:
            runs[key]()
    events = {k: [] for k in order}
    for r in range(7):
        for k in order[r:] + order[:r]:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(3):
                runs[k]()
            end.record()
            events[k].append((start, end))
    torch.cuda.synchronize()
    return {k: [x.elapsed_time(y) / 3 for x, y in pairs] for k, pairs in events.items()}


@torch.no_grad()
def main(tag, selected):
    gpu = torch.cuda.get_device_properties(0)
    print(gpu, torch.__version__, torch.version.cuda)
    assert (
        gpu.multi_processor_count == 78
        and gpu.major == 9
        and torch.cuda.current_stream().cuda_stream == 0
    )
    lib = bench.load("register_reuse")
    bench.OUT = OUT
    OUT.mkdir(parents=True, exist_ok=True)
    profile = tag == "profile"
    a, b, c = [
        torch.empty(s, dtype=torch.float16, device="cuda")
        for s in ((M, K), (K, N), (M, N))
    ]
    ref = torch.empty_like(c, dtype=torch.float32)
    results = {}
    for case in ["uniform"] if profile else ["integer", "uniform"]:
        exact = case == "integer"
        lib.inputs(ptr(a), ptr(b), int(exact))
        lib.reference(ptr(a), ptr(b), ptr(ref))
        layer = bench.make_layer(b)
        w = layer.weight.view(torch.float16).view(K // 8, N, 8)
        bt = torch.empty((N, K), dtype=b.dtype, device=b.device)
        expected = b.view(K // 8, 8, N).transpose(1, 2)

        def old_pack():
            bt.copy_(b.T)
            w.copy_(bt.view(N, K // 8, 8).transpose(0, 1))

        def direct_pack():
            w.copy_(expected)

        def gemm(cfg):
            result = layer(a, outputs=c, compute_config=COMPUTE, tuning_config=cfg)
            assert result.data_ptr() == c.data_ptr()

        def old_full():
            old_pack()
            gemm(base)

        def direct_full():
            direct_pack()
            gemm(base)

        packers = {"two_copy": old_pack, "one_copy": direct_pack}
        runs = {k: (lambda cfg=cfg: gemm(cfg)) for k, cfg in CONFIGS.items()}
        runs["repeat"] = runs["square_stream"]
        runs["two_full"] = old_full
        runs["one_full"] = direct_full
        if selected:
            runs = {k: runs[k] for k in selected}
        row = {"checks": {}}
        for k, run in runs.items():
            print("checking", case, k)
            c.fill_(float("nan"))
            if k.endswith("_full"):
                w.fill_(float("nan"))
            run()
            assert torch.equal(w, expected)
            row["checks"][k] = bench.validate(c, ref, exact)
            if tag == "0" and exact and k in CONFIGS:
                bench.save_source(k, layer, CONFIGS[k])
        if profile:
            assert len(runs) == 1
            for _ in range(5):
                run()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            run()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return
        row["ms"] = time_series(runs, int(tag))
        row["pack_ms"] = time_series(packers, int(tag))
        results[case] = row
        print(
            case,
            {k: round(median(v), 5) for k, v in (row["ms"] | row["pack_ms"]).items()},
        )
    (OUT / f"trial{tag}.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
