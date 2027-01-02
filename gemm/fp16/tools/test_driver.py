"""Shared FP16 driver and pre-extraction measurement invariants."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import driver
from leet_lineage import features
from materialize import materialize
from transition import check_build, HISTORY, SEEDS


class SharedDriver(TestCase):
    def test_migrated_sources_and_launch_notes(self):
        counts = [0, 0]
        for name in driver.INDEX["sources"]:
            src = driver.ROOT / name
            row = driver.verified(src)
            if src.name == "main.cu":
                continue
            with self.subTest(source=name):
                self.assertTrue(row["sass"])
                text = src.read_text()
                self.assertEqual(text.count("int main("), int(src.suffix == ".cu"))
                if "legacy" not in src.parts:
                    counts[0] += 1
                    driver.verify_layout(src)
                else:
                    counts[1] += 1
                    prefix = text.split("__global__")[0]
                    for marker in ("A[M,K]", "B[K,N]", "C[M,N]", "FP16", "M=4096, N=8192, K=8192",
                                   "grid", "block(", "warp"):
                        self.assertIn(marker, prefix)
                    self.assertRegex(prefix, r"<<<|cudaLaunchCooperativeKernel")
        self.assertEqual(counts, [122, 34])

    def test_local_launch_is_explicit_and_matches_the_notes(self):
        src = driver.ROOT / "mainline/grid_312.cu"
        text = src.read_text()
        include = '#include "../benchmark.hpp"'
        for invalid in (text.replace(include, "") + include,
                        text.replace("        dim3 grid(312);", "        dim3 grid(156);"),
                        text.replace("        gemm_fp16_grid_312<<<", "        other<<<"),
                        text.replace("int main(", "int start(")):
            with patch.object(Path, "read_text", return_value=invalid), self.assertRaises(ValueError):
                driver.verify_layout(src)

    def test_legacy_launchers(self):
        legacy = driver.ROOT / "experiments/src/legacy"
        for name in ("benchmark.hpp", "packed.hpp", "experiments/src/legacy/cooperative.hpp"):
            text = (driver.ROOT / name).read_text()
            self.assertNotIn("int main(", text)
            self.assertNotIn("cudaLaunchCooperativeKernel(", text)
            self.assertNotIn("FP16_KERNEL", text)
        shared = (legacy / "shared/main.cu").read_text()
        self.assertIn("gemm<<<grid, 256, Smem>>>", shared.split("int main(")[1])
        for src in (legacy / "standalone").glob("*.cu"):
            before, main = src.read_text().split("int main(")
            self.assertIn('#include "../cooperative.hpp"', before.split("__global__")[0])
            self.assertIn("benchmark<Blocks, LockCount>", main)
            self.assertIn("cudaLaunchCooperativeKernel((void *)gemm, Blocks, 256, args)", main)

    def test_capture_includes_exact_dependencies(self):
        for rel in ("mainline/grid_312.cu", "experiments/src/restore/h12_stream.cu"):
            src = driver.ROOT / rel
            files = [src, *(driver.ROOT / key for key in driver.dependencies(src))]
            lines = [f"{driver.digest(file)}  {file}" for file in files]
            self.assertEqual(driver.check_capture(src, lines), driver.headers(src))
            for invalid in (lines[:-1], lines + lines[1:], lines[::-1], [lines[0], "0" + lines[1], *lines[2:]]):
                with self.assertRaises(ValueError):
                    driver.check_capture(src, invalid)

    def test_previous_samples_require_unchanged_headers(self):
        src = driver.ROOT / "experiments/src/intermediate/mma_prepacked.cu"
        old = driver.verified(src)["before"]
        driver.require_archive(src, old)
        for key in driver.dependencies(src):
            with patch.dict(driver.INDEX["headers"], {key: "changed"}), self.assertRaises(ValueError):
                driver.require_archive(src, old)
        with self.assertRaises(ValueError):
            driver.require_archive(src, "unknown")

    def test_all_patches_and_packed_export(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            self.assertEqual(len(driver.INDEX["patches"]), 19)
            for key, row in driver.INDEX["patches"].items():
                src = materialize(Path(key).stem, out)
                self.assertEqual(driver.digest(src), row["source"])
                self.assertIn('#include "../benchmark.hpp"', src.read_text())
                self.assertIn("return benchmark(argc, argv,", src.read_text())
                if src.stem in {"x", "xa", "xab", "xla", "block_b", "panel_b", "unroll_two"}:
                    self.assertIn("xor-a", features(src.read_text()), src.stem)
            self.assertFalse((out / "packed.hpp").exists())
            name = driver.ROOT / "experiments/src/intermediate/mma_prepacked.cu"
            self.assertEqual(driver.digest(materialize(str(name), out)), driver.digest(name))
            for key in ("packed.hpp", "benchmark.hpp"):
                self.assertEqual(driver.digest(out / key), driver.digest(driver.ROOT / key))
            (out / "benchmark.hpp").write_text("other build")
            with self.assertRaises(FileExistsError):
                materialize("panel_b", out)

    def test_confirmation_seeds_belong_to_benchmark(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            n = "m00_base"
            src = HISTORY[n]
            files = [src, *(Path("gemm/fp16") / key for key in driver.dependencies(src))]
            for path in files:
                (out / path).parent.mkdir(exist_ok=True, parents=True)
                (out / path).write_bytes(path.read_bytes())
            for batch in ("primary", "confirm"):
                if batch == "confirm":
                    header = out / "gemm/fp16/benchmark.hpp"
                    text = header.read_text()
                    for old, new in SEEDS:
                        text = text.replace(old, new)
                    header.write_text(text)
                (out / "source.sha").write_text("".join(f"{driver.digest(out / p)}  {p}\n" for p in files))
                check_build(out, n, batch)
                with self.assertRaises(ValueError):
                    check_build(out, n, "primary" if batch == "confirm" else "confirm")
