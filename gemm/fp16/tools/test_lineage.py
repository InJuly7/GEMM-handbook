"""Regression tests for the signed, inclusive mainline cutoff."""
from unittest import TestCase
from unittest.mock import patch

from leet_lineage import features, without_comments
from experiment_metadata import header, legacy_sources, parse, record, source_root, validate
from lineage import BASE, BATCHES, HISTORICAL_KEPT, HISTORY, MAINLINE, PLAN, CAPTURE, ORIGINAL_BASE, ROUTE, TRACKS, inventory, path_for, verify_historical_threshold


def edge(a, b):
    return {name: {"noise": 0.001, "rounds": [
        {"parent_us": [parent] * 3, "child_us": [child] * 3}
        for parent, child in ((100, a), (200, b))
    ]} for name in ("integer", "uniform")}


class HistoricalThresholdTest(TestCase):
    plan = {"step": {"parent": "base", "point": "work", "group": "mainline"}}

    def test_only_signed_gain_above_limit_passes(self):
        for a, b in [(99.5, 199), (100.5, 201), (99, 200), (100, 200), (105, 210)]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                verify_historical_threshold(self.plan, {"step": edge(a, b)})
        verify_historical_threshold(self.plan, {"step": edge(99.499999, 199)})

    def test_positive_mean_cannot_hide_a_noisy_case(self):
        cases = edge(99, 198)
        cases["integer"]["noise"] = 0.02
        with self.assertRaises(ValueError):
            verify_historical_threshold(self.plan, {"step": cases})

    def test_measurements_and_exception_are_required(self):
        with self.assertRaises(ValueError):
            verify_historical_threshold(self.plan, {})
        with self.assertRaises(ValueError):
            verify_historical_threshold({"p09_ld_b": self.plan["step"]}, {"p09_ld_b": edge(104, 210)})


class ExperimentLayoutTest(TestCase):
    def test_indirect_controls_keep_both_baselines(self):
        for track, name, root, baseline in (
            ("leet", "q08_wait1", "16_next_a", "q07_slots3"),
            ("humming", "c03_square", "24_wgmma_ss", "c02_no_wide"),
        ):
            src = path_for(track, name)
            item = validate(src, PLAN[track], HISTORY)
            self.assertEqual((item.mainline, item.baseline), (root, baseline))
            with patch("experiment_metadata.header", return_value=item._replace(mainline=baseline)):
                with self.assertRaises(ValueError):
                    validate(src, PLAN[track], HISTORY)

    def test_no_invented_mainline_for_historical_sources(self):
        for track in set(TRACKS) - set(BATCHES):
            for src in inventory(track).values():
                self.assertEqual(header(src).mainline, "-")
        legacy = BASE / "experiments/src/legacy"
        self.assertIn(legacy / "dispatch/flat_weight.hpp", legacy_sources(legacy))
        self.assertEqual(header(legacy / "shared/tensor_core/mma.hpp").baseline, "vectorized_copy")
        self.assertEqual(header(legacy / "standalone/mma.cu").baseline, "-")

    def test_incomplete_headers_and_invalid_chains_fail(self):
        with self.assertRaises(ValueError):
            parse("// test | mainline=- | baseline=- | direction=reference", "test")
        for target in ("missing", "child"):
            with self.assertRaises(ValueError):
                source_root("child", {"child": {"parent": target}}, {})

    def test_batches_share_directories_without_mixing_measurements(self):
        root = BASE / "experiments"
        seen = set()
        for track in TRACKS:
            group = "controls" if track in BATCHES else "restore"
            files = inventory(track)
            self.assertEqual(files.keys(), PLAN[track].keys())
            self.assertTrue(seen.isdisjoint(files))
            seen.update(files)
            for name, src in files.items():
                if name in HISTORY:
                    continue
                self.assertEqual(src, root / "src" / group / f"{name}.cu")
                self.assertTrue(src.read_text().splitlines()[2].startswith("// 思路来源: "))
                self.assertEqual(record(src)[0], root / "report" / group / f"{name}.md")

    def test_provenance_is_in_kernel_headers(self):
        root = BASE / "experiments"
        groups = {p.name.lower() for p in root.rglob("*") if p.is_dir()}
        self.assertTrue(groups.isdisjoint({"leet", "humming", "sm80", "sm90"}))
        legacy = root / "src/legacy"
        for pattern in ("shared/*/*.hpp", "standalone/*.cu", "dispatch/flat_weight.hpp"):
            for src in legacy.glob(pattern):
                self.assertIn("// 思路来源: ", src.read_text()[:600], src)


class MainlineTest(TestCase):
    def test_semantic_files_preserve_measurement_identifiers(self):
        files = inventory("mainline")
        self.assertEqual(list(files), list(MAINLINE))
        kept = [*range(1, 10), 13, 16]
        self.assertEqual(len(files), 16)
        self.assertEqual([int(CAPTURE[n][:2]) for n in files if n in HISTORY], kept)
        self.assertTrue(all(not p.name[0].isdigit() for p in files.values()))
        self.assertEqual(len(HISTORY), 25)
        for i, (name, src) in enumerate(HISTORY.items(), 1):
            folder = "mainline" if i in kept else "experiments/src/intermediate"
            self.assertEqual(src.parent, BASE / folder)
            self.assertTrue(CAPTURE[name].startswith(f"{i:02d}_"))
            self.assertEqual(src.read_text().splitlines()[1].split()[1], name)

    def test_direct_and_retained_baselines(self):
        specs = {n: spec for batch in BATCHES for n, spec in PLAN[batch].items()}
        parent = retained = "-"
        for i, name in enumerate(HISTORY, 1):
            if i in (1, 17):
                parent = retained = "-"
            self.assertEqual(specs[name]["parent"], parent)
            self.assertEqual(ORIGINAL_BASE[name], retained)
            parent = name
            if name in HISTORICAL_KEPT:
                retained = name

    def test_each_retained_step_respects_handbook_and_variable_limit(self):
        from audit_route import verify_route, HANDBOOK
        verify_route(catalog=(HANDBOOK / "curriculum.json").exists())
        counts = [len(row["points"]) for row in ROUTE.values()]
        self.assertEqual([n for n in MAINLINE if ROUTE[n]["base"] == "-"], ["p00_thread4"])
        self.assertEqual([n for n in MAINLINE if ROUTE[n].get("kind")], [])
        self.assertEqual(ROUTE["wgmma_panel"]["base"], "p15_next_a")
        for bad in (dict(base="-"), dict(kind="optimization"), dict(points=["flat-b"])):
            with patch.dict(ROUTE["wgmma_panel"], **bad), self.assertRaises(ValueError):
                verify_route()
        self.assertEqual([counts.count(x) for x in range(4)], [1, 11, 3, 1])
        with patch.dict(ROUTE["stream_64"], base="m03_unroll"):
            with self.assertRaises(ValueError):
                verify_route()
        with patch.dict(ROUTE["p12_async_a"], points=["async-b"]):
            with self.assertRaisesRegex(ValueError, "invalid optimization points"):
                verify_route()


class MainlineCoordinates(TestCase):
    def test_operand_and_output_indices(self):
        for name, src in MAINLINE.items():
            body = without_comments(src.read_text()).split("__global__", 1)[1].split("int main(", 1)[0]
            with self.subTest(kernel=name):
                for access in ("ld_gmem_A", "ld_gmem_B", "st_gmem_C"):
                    for axis in ("r", "c"):
                        self.assertIn(f"{access}_{axis} =", body)
                self.assertIn("ld_reg_C_c", body)
                if "extern __shared__" in body:
                    self.assertIn("constexpr int elems = 128 * 16 / 256;", body)
                    for matrix in ("AB" if "*sb = smem" in body else "A"):
                        for op in ("ld", "st"):
                            for axis in ("r", "c"):
                                self.assertIn(f"{op}_smem_{matrix}_{axis} =", body)
                if "if (split)" in body:
                    self.assertNotIn("last =", body.split("for (int round", 1)[0])
                    for op in ("ld", "st"):
                        for axis in ("r", "c"):
                            self.assertIn(f"{op}_gmem_P_{axis} =", body)
                self.assertNotIn("acc[st_reg_C_r][ld_reg_B_c]", body)

    def test_xor_must_match_at_both_ends(self):
        for name in ("p12_async_a", "p15_next_a"):
            src = MAINLINE[name].read_text()
            self.assertIn("xor-a", features(src))
            for op in ("ld", "st"):
                xor = f" ^ (({op}_smem_A_r & 4) << 1)"
                line, = (line for line in src.splitlines() if xor in line)
                broken = src.replace(line, line.replace(xor, "") + " // " + line)
                with self.subTest(kernel=name, op=op), self.assertRaisesRegex(ValueError, "XOR"):
                    features(broken)

    def test_simt_columns_must_match(self):
        for name in ("p00_thread4", "p05_vector_b"):
            src = MAINLINE[name].read_text()
            for index in ("st_reg_B_c", "ld_reg_C_c"):
                line, = (line for line in src.splitlines() if f"pair * {index};" in line)
                broken = src.replace(line, line.replace("pair *", "4 *") + " // " + line)
                with self.subTest(kernel=name, column=index), self.assertRaisesRegex(ValueError, "columns"):
                    features(broken)
