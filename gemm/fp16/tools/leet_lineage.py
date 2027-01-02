"""Check the LeetCUDA path independently of the old restoration order."""
import re
import driver


def without_comments(text):
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


def features(s):
    # Track the actual implementation including the host launch, not file names.
    body = s.split("__global__ void __launch_bounds__(256) gemm(", 1)[1].split("constexpr int Stages")[0]
    body = without_comments(body)
    named = "st_gmem_C_r" in body
    markers = {
        "thread-m": "blockIdx.y * 128",
        "stage-a": "half *sa = smem",
        "stage-b": "*sb = smem +",
        "vector-a": "half *ad = sa +",
        "vector-b": "half *bd = sb +",
        "mma": "HMMA16816(acc",
        "ld-a": "LDMATRIX_X4(ra",
        "ld-b": "LDMATRIX_X2_T(rb",
        "pad-b": "LDB = 136;",
        "xor-a": "physical = ak ^ ((ar & 4) << 1);",
        "async-a": "CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(ad)), as, 16);",
        "async-b": "CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(bd)), bs, 16);",
        "lookahead": "for (int i = STAGES - 1; i < tiles; ++i)",
        "wait1": "CP_ASYNC_WAIT_GROUP(1);",
        "next-a": "read_a(0, 0);",
        "next-b": "read_b(0, 0);",
        "stripe": "blockIdx.z * gridDim.x",
        "lane-n": "wn + 8 * j + lane % 4 * 2",
    }
    if named:
        for mat in "AB":
            markers["vector-" + mat.lower()] = f"half *st_smem_{mat} = s{mat.lower()} +"
            markers["async-" + mat.lower()] = f"CP_ASYNC_CA(uint32_t(__cvta_generic_to_shared(st_smem_{mat})), ld_gmem_{mat}, 16);"
        markers["xor-a"] = "st_smem_A_c = tid % (16 / elems) * elems ^ ((st_smem_A_r & 4) << 1);"
    found = {point for point, marker in markers.items() if marker in body}
    if "read_a(stage, 0);" in body:
        found.add("next-a")
    stages = int(re.search(r"constexpr int Stages = (\d+),", s)[1])
    if stages >= 2:
        found.add("slots2")
    if stages >= 3:
        found.add("slots3")
    expected = 3 if "slots3" in found else 2 if "slots2" in found else int("stage-a" in found)
    if stages != expected or ("mma" in found and f"constexpr int STAGES = {stages};" not in body):
        raise ValueError("host and device stages differ")
    if ("stripe" in found) != ("BlockSwizzle = true;" in s):
        raise ValueError("mismatched CTA mapping")
    read_xor = "ld_smem_A_c = (lane / 16) * 8 ^ ((ld_smem_A_r & 4) << 1);" if named else "(c ^ ((r & 4) << 1))"
    if ("xor-a" in found) != (read_xor in body):
        raise ValueError("mismatched XOR addressing")
    if "mma" not in found and named:
        for mat, index in (("B", "st_reg_B_c"), ("C", "ld_reg_C_c")):
            layer = "st_gmem" if mat == "C" else "ld_smem" if "stage-b" in found else "ld_gmem"
            if f"{layer}_{mat}_c = wn + lane % 4 * cols + pair * {index};" not in body:
                raise ValueError("SIMT input and output columns differ")
    elif "mma" not in found:
        lane = "wn + 8 * j + lane % 4 * 2" if "lane-n" in found else "wn + lane % 4 * 8 + 2 * j"
        if body.count(lane) != 2:
            raise ValueError("SIMT input and output columns differ")
    copies = len(found & {"async-a", "async-b"})
    if (body.count("CP_ASYNC_COMMIT_GROUP();") != int(bool(copies))
            or body.count("CP_ASYNC_CA(") != copies
            or (copies and "CP_ASYNC_WAIT_GROUP(0);" not in body)):
        raise ValueError("wrong copy group or missing drain")
    if copies and body.split("CP_ASYNC_COMMIT_GROUP();")[0].count("for (int p = 0; p < 2; ++p)") != 1:
        raise ValueError("expected interleaved A/B copies")
    if re.search(r"CP_ASYNC_CG|cp\.async\.cg|L2::|__shfl|\bR[AB]\[2\]|issue\([01]\)|\b(?:col_id|store4)\b", s):
        raise ValueError("unexpected cache, unroll, register or store path")
    if "mma" in found:
        if body.count("for (int p = 0; p < 2; ++p)") != 2:
            raise ValueError("unexpected manual K16 expansion")
        fragments = (("ld_reg_B_c < 4; ++ld_reg_B_c", "uint32_t ra[4][4];", "uint32_t rb[4][2];")
                     if named else ("j < 4; ++j", "uint32_t ra[4][4], rb[4][2];"))
        if any(marker not in body for marker in fragments):
            raise ValueError("unexpected fragment scheduling")
        if "wait1" in found and not {"lookahead", "slots3"} <= found:
            raise ValueError("wait_group 1 would allow reading an incomplete tile")
    return found


def verify_sources(files, plan):
    seen = {"-": set()}
    harness = None
    route = ("thread-base thread-m stage-a stage-b vector-a vector-b mma ld-a pad-b ld-b xor-a "
             "async-b async-a slots2 lookahead next-a").split()
    if [s["point"] for s in plan.values() if s["group"] in ("mainline", "intermediate")] != route:
        raise ValueError("unexpected optimization in the LeetCUDA mainline")
    prev = "-"
    for name, spec in plan.items():
        src, parent = files[name], spec["parent"]
        if spec["group"] != ("mainline" if "mainline" in src.parts else src.parent.name):
            raise ValueError(f"group mismatch {name}")
        if spec["group"] in ("mainline", "intermediate"):
            if parent != prev:
                raise ValueError(f"skipped a mainline step at {name}")
            prev = name
        point = spec["point"].removeprefix("control-")
        s = src.read_text()
        driver.verify_layout(src)
        common = s.split("constexpr int BPad = ", 1)[1].split("\n", 1)[1]
        if harness is None:
            harness = common
        if common != harness:
            raise ValueError(f"unexpected launch, reference or timing change in {name}")
        actual = features(s)
        if point.startswith("remove-"):
            removed = point.removeprefix("remove-").removesuffix("-final")
            expected = seen[parent] - {removed}
        else:
            expected = seen[parent] | ({point} if parent != "-" else set())
        if actual != expected or (parent != "-" and actual == seen[parent]):
            raise ValueError(f"unexpected change in {name} vs {parent}: {actual ^ expected}")
        seen[name] = actual


def verify_product(src, sass, metrics=None):
    points = features(src.read_text())
    body, = [s for s in sass.split("Function : ") if s.startswith("_Z4gemm")]
    copies = len(points & {"async-a", "async-b"})
    if src.parent.name in ("mainline", "intermediate") and "LDGSTS.E.LTC128B" in body:
        raise ValueError(f"compiler-selected L2 hint in {src}")
    expected = {"HMMA.16816.F16": "mma" in points, "LDSM.16.M88.4": "ld-a" in points,
                "LDSM.16.MT88.2": "ld-b" in points, "LDGSTS.E.": bool(copies)}
    if any((op in body) != enabled for op, enabled in expected.items()) or re.search(r"SHFL\.|STG\.E\.128|LDGSTS\.E\.BYPASS", body):
        raise ValueError(f"unexpected machine code in {src}")
    if metrics is not None:
        for mode, count in (("bypass", 0), ("access", copies * 8388608)):
            if metrics[f"sm__sass_inst_executed_op_ldgsts_cache_{mode}.sum"] != count:
                raise ValueError(f"wrong dynamic LDGSTS count in {src}")
