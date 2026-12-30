"""Guard against selecting the standalone <6,3> in a <6,2> namespace."""

import gzip
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import importlib.util

spec = importlib.util.spec_from_file_location(
    "native_audit", Path(__file__).with_name("analyze.py")
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class Native(unittest.TestCase):
    def test_reject_forward_as_reverse(self):
        source = Path(__file__).parent / "S4-clean/raw/forward-1769-0.log"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for order in audit.orders:
                (root / f"{order}-1769-0.log").write_bytes(source.read_bytes())
            with self.assertRaisesRegex(ValueError, "reverse-1769-0.log"):
                audit.timing(root, 1769, 0)

    def test_contaminated_counters(self):
        folder = Path(__file__).parent / "S4-clean"
        times = audit.timing(folder / "raw", 1769, 0)
        for group, key in [
            ("math", "SQ_WAVES"),
            ("math", "SQ_INSTS_BRANCH"),
            ("math", "SQ_INSTS_MMOP_FP8"),
            ("lanes", "SQ_INSTS_VMEM_WR"),
        ]:
            rows = audit.read(folder / f"verified/{group}-1769-0/out.csv")
            rows[1][key] = str(int(rows[1][key]) + 1)
            with patch.object(audit, "read", return_value=rows):
                with self.assertRaisesRegex(ValueError, key):
                    audit.pmcs(folder, 1769, 0, times, [group])

    @classmethod
    def setUpClass(cls):
        with gzip.open(Path(__file__).parent / "S4-build/raw/bench.s.gz", "rt") as f:
            cls.asm = f.read()

    def test_actual_instantiations(self):
        for i in (3, 7, 8, 9, 10):
            count = audit.instructions(i, self.asm)["v_mmac_f32_16x16x32_fp8_fp8"]
            self.assertEqual(count, 64 if i in (8, 10) else 96)

    def test_missing_or_duplicate(self):
        for i in (8, 10):
            key = audit.mangled(i)
            for replacement in ("removed", key + "bad:\n" + key):
                with self.assertRaisesRegex(ValueError, "definitions"):
                    audit.instructions(i, self.asm.replace(key, replacement))

    def test_wrong_mmac(self):
        with self.assertRaisesRegex(ValueError, "MMAC"):
            audit.instructions(
                8, self.asm.replace("v_mmac_f32_16x16x32_fp8_fp8", "bad")
            )

    def test_wrong_template(self):
        for i in (8, 10):
            for hip, s in [
                (True, audit.mangled(i) + "vPKh"),
                (
                    False,
                    f"mqa{i:02d}::paged_mqa_logits_grouped_native_fp8_kernel<6, 2>(unsigned char const*)",
                ),
            ]:
                audit.check_symbol(i, s, hip)
                with self.assertRaisesRegex(ValueError, "wrong symbol"):
                    audit.check_symbol(
                        i, s.replace("Li2E", "Li3E").replace(" 2>", " 3>"), hip
                    )

    def test_page_assignment(self):
        for L in (256, 1769):
            for i in (3, 7, 8, 9, 10):
                grid, block, rows = audit.geometry(i, L)
                p = grid // (30 // rows)
                pages = [
                    4 * c + w
                    for seed in range(p)
                    for w in range(block // 64)
                    for c in range(seed, (L + 3) // 4, p)
                    if 4 * c + w < L
                ]
                self.assertEqual(sorted(pages), list(range(L)))
                self.assertEqual(
                    sum(32 * rows for _ in pages) * (30 // rows), 32 * 30 * L
                )


if __name__ == "__main__":
    unittest.main()
