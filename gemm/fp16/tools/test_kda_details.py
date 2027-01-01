"""Check the published KDA table offline, and replay against local exports when present."""
import ast
import json
from pathlib import Path
import re
from unittest import TestCase, skipUnless

from kda_details import COUNT_UNITS, LABELS, MISSING, detail_rows
from lineage import BATCHES, EXTRA, HISTORY, MAINLINE, NEW, PLAN
from report import ARCHIVE, PAGES

PRESET = Path("third-party/kda/skills/kernel-profiling/scripts/ncu_utils.py")


def table(name):
    block = PAGES[name].read_text().split("<details>")[1].split("</details>")[0]
    rows = [line for line in block.splitlines() if line.startswith("|")]
    assert rows[:2] == ["| 指标英文(中文) | 数值 |", "|---|---:|"]
    return rows[2:]


class DetailTables(TestCase):
    @skipUnless(PRESET.is_file(), "KDA submodule unavailable")
    def test_preset_matches_kda_without_importing_ncu_report(self):
        assignments = ast.parse(PRESET.read_text()).body
        keys = next(ast.literal_eval(node.value) for node in assignments
                    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "KEY_METRICS")
        self.assertEqual(list(LABELS), keys)

    def test_all_lessons_keep_the_full_ordered_preset(self):
        self.assertEqual(len(HISTORY), 25)
        self.assertEqual(len(LABELS), 123)
        self.assertEqual(len(MISSING), 5)
        for name in HISTORY | EXTRA | MAINLINE:
            with self.subTest(name=name):
                rows = table(name)
                self.assertEqual(len(rows), 123)
                for row, key in zip(rows, LABELS):
                    title, cell = row.strip("| ").split(" | ")
                    self.assertTrue(title.startswith(f"`{key}`("), title)
                    self.assertRegex(title, r"[一-鿿].*\)$")
                    if key in MISSING:
                        self.assertRegex(cell, r"^N/A \(.+\)$")
                    else:
                        self.assertRegex(cell, r"^[\d.e+-]+ \S+$")
                self.assertTrue(any(" | 0 " in row or " | 0.0 " in row for row in rows))

    @skipUnless((ARCHIVE / "leet/kda/metrics_key_p00_thread4.json").is_file(), "no local KDA archive")
    def test_each_cell_against_its_own_launch(self):
        for name in HISTORY.keys() & PLAN["leet"].keys():
            with self.subTest(name=name):
                folder = ARCHIVE / next(t for t in BATCHES if name in PLAN[t]) / "kda"
                keys = json.loads((folder / f"metrics_key_{name}.json").read_text())
                raw = {x["name"]: x for x in json.loads((folder / f"metrics_all_{name}.json").read_text())}
                audit = json.loads((folder / "coverage.json").read_text())[name]
                rows = table(name)
                self.assertEqual(rows, list(detail_rows(folder, name, raw)))
                self.assertEqual(set(audit["missing"]), MISSING)
                for key, row in zip(LABELS, rows):
                    if key in MISSING:
                        self.assertIsNone(keys[key])
                        self.assertNotIn(key, raw)
                        continue
                    self.assertEqual(raw[key]["value"], keys[key])
                    unit = raw[key]["unit"] or COUNT_UNITS[key]
                    self.assertTrue(row.endswith(f" | {keys[key]} {unit} |"), row)
                # A real count overwritten with zero must not be silently published.
                raw["launch__grid_size"]["value"] = 0
                with self.assertRaisesRegex(ValueError, "launch__grid_size"):
                    list(detail_rows(folder, name, raw))

    def test_added_launches_match_their_captures(self):
        from mainline_report import Capture, details
        from step_trials import DATA, IDS
        from reselection import ROWS, STEPS
        for name in NEW:
            capture = Capture(None, None, name)
            self.assertEqual(table(name), details(capture)[5:-2])
            raw = ROWS[name]["counters"] if name in STEPS else DATA["counters"][IDS[name]]
            for key in LABELS.keys() - MISSING:
                self.assertEqual(raw[key], capture.meta["keys"][key])
