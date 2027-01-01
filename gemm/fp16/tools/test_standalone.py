"""Check the published CUDA specializations even without a local CUDA installation."""
from unittest import TestCase
from unittest.mock import patch

from lineage import MAINLINE, PLAN, ROUTE_BASE, inventory
from mainline_report import details
from report import PAGES, ROUTE
from standalone import kernel_name, verify_product, verify_source, verify_sources
from standalone_report import DIRECTORY, ROWS, Edge, capture, mainline_edge, read_snapshot
from test_kda_details import table


class StandaloneTest(TestCase):
    def test_all_sources_and_profiles(self):
        self.assertEqual(set(ROWS), PLAN["humming"].keys() | PLAN["experiments"].keys() | {"wgmma_wide"})
        for track in ("humming", "experiments"):
            verify_sources(inventory(track), PLAN[track])
        for n, row in ROWS.items():
            with self.subTest(name=n):
                cap = capture(n)
                self.assertEqual(table(n), details(cap)[5:-2])
                self.assertNotEqual(row["sass"], row["old_sass"])
                self.assertEqual(len(table(n)), 123)
                self.assertEqual(sum("N/A" in r for r in table(n)), 5)
                page = PAGES[n].read_text()
                self.assertIn(f"{cap.us:.1f} us", page)
                if n == "m00_base":
                    self.assertIn(f"{mainline_edge(ROUTE_BASE[n], n).b.us:.1f} us", page.splitlines()[2])

    def test_direct_pairs_and_retained_confirmations(self):
        for track in ("humming", "experiments"):
            for n, spec in PLAN[track].items():
                if spec["parent"] != "-":
                    Edge(spec["parent"], n)
        rows = (ROUTE.parent.parent / "README.md").read_text().splitlines()
        for n in MAINLINE.keys() & ROWS.keys():
            parent = ROUTE_BASE[n]
            if parent == "-":
                continue
            edge = mainline_edge(parent, n)
            line, = (s for s in rows if f"]({MAINLINE[n].name})" in s)
            self.assertIn(f"{edge.speed:.3f}x", line)
            self.assertIn(edge.fresh["G"], PAGES[n].read_text())
        self.assertEqual(Edge("h08_tma_c", "h09_roles").batch, "reg")
        self.assertEqual(Edge("h08_tma_c", "x05_bounds").batch, "restore")

    def test_non_sdk_includes_and_raw_or_renamed_ptx(self):
        for key, macro in (("m00_base", "HMMA16816"), ("m07_ss", "WGMMA_M64N64K16_F16F16F16"),
                           ("m00_base", "LDMATRIX_X4"), ("m00_base", "CP_ASYNC_CG")):
            src = MAINLINE[key]
            code = src.read_text()
            for bad in [code.replace(macro, "MY_MMA")] + [
                code + "\n" + s for s in ('#include<humming/utils/all.cuh>', '#include "other.h"',
                                          '# include<local.cuh>', '__asm__ volatile("nop;");', 'asm volatile("nop;");')
            ]:
                with patch("pathlib.Path.read_text", return_value=bad), self.assertRaises(ValueError):
                    verify_source(src)

    def test_strategy_symbols_are_unique_and_match_the_source(self):
        sources = [capture(n).src for n in ROWS]
        self.assertEqual(len({kernel_name(p) for p in sources}), len(sources))
        for src in sources:
            name = f"gemm_fp16_{src.stem}"
            self.assertEqual(kernel_name(src), name)
            code = src.read_text()
            self.assertEqual(code.count(name), 3)
            with patch("pathlib.Path.read_text", return_value=code.replace(name, "humming")), self.assertRaises(ValueError):
                verify_source(src)

    def test_ignored_register_reallocation_is_rejected(self):
        src = inventory("experiments")["h10_registers"]
        name = kernel_name(src)
        ops = (f"Function : _Z{len(name)}{name} HGMMA. UTMALDG. UTMASTG. UTMAPF. "
               "USETMAXREG.DEALLOC.CTAPOOL 0x18; USETMAXREG.TRY_ALLOC.CTAPOOL 0xe8;")
        verify_product(src, ops)
        for invalid in (ops.split("USETMAXREG")[0], ops.replace("0xe8", "0x80"), ops.replace(name, "wrong_kernel")):
            with self.assertRaises(ValueError):
                verify_product(src, invalid)

    def test_no_silent_reuse_after_changes(self):
        with patch("pathlib.Path.read_bytes", return_value=b"modified"):
            with self.assertRaises(ValueError):
                read_snapshot(DIRECTORY / "measurements.json")
            with self.assertRaises(ValueError):
                capture("m08_stream")
