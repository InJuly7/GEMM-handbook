"""One edit per Humming specialization, from the simple kernel to SM90 dispatch."""

from collections import OrderedDict

TARGET = dict(
    block_shape=(64, 256, 32),
    warp_shape=(64, 64, 32),
    use_stream_k=True,
    use_f16_accum=True,
    num_sms=78,
    num_stages=3,
    num_ctas_per_sm=2,
    use_tma=True,
    use_warp_spec=True,
    mma_type="wgmma",
    raster_group_m=36,
)


def variants():
    base = TARGET | dict(
        block_shape=(128, 128, 32),
        warp_shape=(64, 32, 32),
        use_tma=False,
        use_warp_spec=False,
        use_stream_k=False,
        mma_type="mma",
        raster_group_m=1,
    )
    configs = OrderedDict()

    def step(name, parent, strategy, **changes):
        config = configs[parent][2] | changes if parent in configs else changes
        configs[name] = (parent, strategy, config)

    step("humming_mma", "prefetch_256", None, **base)
    step("wide_cta", "humming_mma", "cta-tiling", block_shape=(64, 256, 32))
    step("wide_warp", "wide_cta", "warp-mma-tiling", warp_shape=(64, 64, 32))
    step("wgmma", "wide_warp", "tensor-core-dispatch", mma_type="wgmma")
    step(
        "tma_a",
        "wgmma",
        "tma-load",
        use_tma=True,
        use_tma_b=False,
        use_tma_c=False,
        use_tma_bs=False,
    )
    step("tma_b", "tma_a", "tma-load", use_tma_b=True)
    step("tma_scale", "tma_b", "tma-load", use_tma_bs=True)
    step("tma_store", "tma_scale", "tma-store", use_tma_c=True)
    step("warp_specialized", "tma_store", "warp-specialization", use_warp_spec=True)
    step("grouped_raster", "warp_specialized", "block-swizzle", raster_group_m=36)
    step("humming", "grouped_raster", "work-partition", use_stream_k=True)
    step("square_wgmma", "humming_mma", "tensor-core-dispatch", mma_type="wgmma")
    step("thin_wgmma", "square_wgmma", "cta-tiling", block_shape=(64, 256, 32))
    step("stream_first", "wgmma", "work-partition", use_stream_k=True)
    step("stream_raster", "stream_first", "block-swizzle", raster_group_m=36)
    step("square_stream", "square_wgmma", "work-partition", use_stream_k=True)
    step("thin_stream", "square_stream", "cta-tiling", block_shape=(64, 256, 32))
    return configs


BRIDGE = {
    "register_reuse": (None, None, None),
    "linear_grid": ("register_reuse", "block-swizzle", None),
    "linear_warp": ("linear_grid", "warp-swizzle", None),
    "flat_weight": ("linear_warp", "layout-transform", None),
    "persistent": ("flat_weight", "persistent-scheduling", None),
    "prefetch_256": ("persistent", "cache-policy", None),
}
