"""Check the published FP16 lessons without requiring the local GPU archives."""
import re
from unittest import TestCase
from unittest.mock import patch

from lineage import BATCHES, HISTORY, MAINLINE, PLAN, ROUTE_BASE, CAPTURE, ORIGINAL_BASE
from mainline_lessons import LESSONS
from mainline_report import ARCHIVED, FRESH, RECORDS, Capture, route_pair, validation_results
from report import ARCHIVE, PAGES, ROUTE, main


class PublishedLessons(TestCase):
    def test_route_and_page_agree(self):
        rows = [line.split("|")[1:-1] for line in ROUTE.read_text().splitlines() if line.startswith("| [")]
        self.assertEqual(len(rows), len(MAINLINE))
        self.assertEqual(LESSONS.keys(), HISTORY.keys() | MAINLINE.keys())
        for i, ((name, src), row) in enumerate(zip(MAINLINE.items(), rows), 1):
            page = PAGES[name].read_text()
            self.assertIn(f"({src.stem}.md)", row[0])
            self.assertIn(f"({src.stem}.md)", (RECORDS / "README.md").read_text())
            self.assertTrue((RECORDS / PAGES[name].name).is_file())
            self.assertIn(f"{row[3].strip()} us", page.splitlines()[2])
            if ROUTE_BASE[name] == "-":
                self.assertEqual(row[1].strip(), "起点")
                self.assertEqual([x.strip() for x in row[4:6]], ["-", "-"])
                self.assertNotIn("上一版", page)
            else:
                for value in row[4:6]:
                    self.assertIn(value.strip(), page.splitlines()[2])
                self.assertIn("```diff", page)

    def test_one_measured_table_per_candidate_and_one_folded_detail(self):
        for n in HISTORY | MAINLINE:
            page = PAGES[n].read_text()
            body, detail = page.split("<details>")
            detail, _ = detail.split("</details>")
            rows = re.findall(r"^\| [A-Z](?:\+[A-Z])* \| \[[^\]]+\]\([^)]+\)", body, re.M)
            bridges = 0
            self.assertEqual(body.count("### 整组过渡"), bridges)
            for marker in ("**观察**", "**分析**", "**策略**", "| 指标英文(中文) | 基线数值 | 该优化版本 Kernel 数值 |"):
                self.assertEqual(len(rows) + bridges, body.count(marker), n)
            self.assertIn("| 指标英文(中文) | 数值 |", detail)
            self.assertTrue(all(l.count("|") == 3 for l in detail.splitlines() if l.startswith("|")), n)
        self.assertIn("| F | [c09_raster]", PAGES["m08_stream"].read_text())
        for n, match in (("m04_persistent", "c03_square"), ("m05_cta", "c02_no_wide")):
            page = PAGES[n].read_text()
            self.assertIn(f"| B | [{match}]", page)
            self.assertNotIn("## 3. 协同优化", page)

    def test_original_order_and_retained_steps(self):
        history = (ARCHIVED / "README.md").read_text()
        self.assertEqual(sum(line.startswith("| [") for line in history.splitlines()), 25)
        for n, src in HISTORY.items():
            folder = ROUTE.parent if n in MAINLINE else ARCHIVED
            self.assertEqual(PAGES[n], folder / (src.stem + ".md"))
            self.assertIn(src.stem + ".md)", history)
            page = PAGES[n].read_text()
            base = ORIGINAL_BASE[n]
            if base == "-":
                continue
            source = HISTORY[base].stem
            row = FRESH[CAPTURE[base][:2], CAPTURE[n][:2]]
            if n in PLAN["humming"]:
                self.assertIn(row["G"], history)
                self.assertIn("独立 CUDA 版", page)
                self.assertIn("单文件复测", (RECORDS / PAGES[n].name).read_text())
                if n not in MAINLINE:
                    self.assertIn("**归档原因**", page)
                continue
            if base == ROUTE_BASE.get(n, base):
                self.assertIn(row["G"], page)
            else:
                self.assertIn(row["G"], (RECORDS / PAGES[n].name).read_text())
            self.assertEqual(n in MAINLINE, row["decision"] == "主测提速")
            if n in MAINLINE:
                self.assertIn(f"[上一版]({MAINLINE[ROUTE_BASE[n]].stem}.md)", page)
            else:
                self.assertIn("**归档原因**", page)
            record = (RECORDS / PAGES[n].name).read_text()
            spec = next(PLAN[t][n] for t in BATCHES if n in PLAN[t])
            for parent in {spec["parent"], base}:
                self.assertIn(f"### {HISTORY[parent].stem} -> {src.stem}", record)
        self.assertIn("0.63570%", PAGES["m08_stream"].read_text())
        self.assertIn("0.90692%", PAGES["p08_pad_b"].read_text())

    def test_edited_validation_summary_is_rejected(self):
        path = RECORDS / "fresh.tsv"
        data = path.read_bytes()
        for token in ("+7.10412%", "主测提速"):
            changed = data.replace(token.encode(), b"0", 1)
            with patch("pathlib.Path.read_bytes", return_value=changed):
                with self.assertRaisesRegex(ValueError, "independent validation changed"):
                    validation_results(path)

    def test_adjacent_switch_is_measured_but_not_promoted(self):
        from transition import Switch, read_pair
        edge = Switch()
        self.assertLess(edge.speed, 1)
        self.assertFalse(edge.passed)
        self.assertEqual(ROUTE_BASE[edge.b.name], edge.a.name)
        self.assertEqual(ROUTE_BASE["m03_unroll"], edge.b.name)
        self.assertIn("[下一版](mma_prepacked.md)", PAGES[edge.a.name].read_text())
        self.assertIn("[下一版](consumer_unroll.md)", PAGES[edge.b.name].read_text())
        for result in (edge.results, edge.confirmation):
            for case in ("uniform", "integer"):
                self.assertLess(result[case][2], -result[case][3])
        record = (RECORDS / "mma_prepacked.md").read_text()
        self.assertIn("未通过性能准入", record)
        self.assertIn(edge.fresh["G"], record)
        with patch("pathlib.Path.read_bytes", return_value=b"changed"):
            with self.assertRaisesRegex(ValueError, "changed implementation-switch"):
                read_pair()

    def test_historical_pass_alone_cannot_promote_12(self):
        folder = ARCHIVE / "leet"
        if not (folder / "cleanL.log").is_file():
            self.skipTest("no historical timing archive")
        c = Capture(folder, "leet", "p11_async_b")
        pair = route_pair(folder, "leet", c)
        self.assertTrue(pair.passed)
        self.assertFalse(pair.confirmed)
        with patch.dict(FRESH, {("09", "12"): {"decision": "主测提速"}}):
            with self.assertRaisesRegex(ValueError, "two-stage screening"):
                route_pair(folder, "leet", c)

    def test_adhoc_and_mainline_only_runs_do_not_publish(self):
        for flags in (["--track", "mainline"], ["--out", "codex-output/fresh"]):
            with patch("sys.argv", ["report.py", "--page", "06", *flags]), \
                 patch("mainline_report.measurement_summary") as summary, \
                 patch("mainline_report.render") as publish:
                main()
                summary.assert_called_once()
                self.assertEqual(summary.call_args.args[-1], "p05_vector_b")
                publish.assert_not_called()

    def test_summary_reproduces_step_comparisons(self):
        import step_trials as trials
        from types import SimpleNamespace
        rows = [s.split("|")[1:-1] for s in (ROUTE.parent.parent / "README.md").read_text().splitlines()
                if s.startswith("| [")]
        self.assertEqual(len(rows), len(MAINLINE))
        for n, cells in zip(MAINLINE, rows):
            name, baseline, speed = map(str.strip, cells)
            previous = ROUTE_BASE[n]
            self.assertIn(MAINLINE[n].name, name)
            self.assertEqual(baseline, "起点" if previous == "-" else MAINLINE[previous].stem)
            page = PAGES[n].read_text()
            if previous != "-":
                self.assertIn(f"加速 {speed}", page.splitlines()[2])
                self.assertIn(f"[上一版]({baseline}.md)", page)
            if n in trials.BATCH:
                edge = trials.Step(SimpleNamespace(name=previous), SimpleNamespace(name=n))
                self.assertEqual(speed, f"{edge.speed:.3f}x")
                self.assertIn(edge.fresh["G"], page)
        with patch("pathlib.Path.read_bytes", return_value=b"changed"):
            with self.assertRaises(ValueError):
                trials.read_measurements(trials.STEP_DIR / "measurements.json")
