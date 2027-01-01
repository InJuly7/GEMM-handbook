"""Exercise failed, incomplete and detached comparisons before publication."""
from collections import Counter
from unittest import TestCase, skipUnless
from unittest.mock import patch

import mainline_report as publication
from lineage import MAINLINE, ROUTE_BASE
from report import ARCHIVE, PAGES
import reselection as search


class ReselectionTest(TestCase):
    def test_initial_and_independent_results_are_both_required(self):
        for n, batches in search.STEPS.items():
            accepted = search.selected(n)
            self.assertEqual(accepted.a.name, ROUTE_BASE[n])
            self.assertTrue(accepted.passed and accepted.confirmed)
            self.assertIn(accepted.fresh["G"], PAGES[n].read_text())
            for batch in batches:
                samples = search.ROWS[n]["runs"][batch]
                with self.subTest(n=n, batch=batch):
                    with patch.dict(samples, {}, clear=True), self.assertRaises((KeyError, ValueError)):
                        search.selected(n)
                    for case in ("uniform", "integer"):
                        with patch.dict(samples["rev"][case], ms=[1000] * 7), self.assertRaises(ValueError):
                            search.selected(n)

    @skipUnless((ARCHIVE / "leet").is_dir(), "no local timing archive")
    def test_publisher_rejects_any_gap_or_failed_step(self):
        valid = publication.validate_route(ARCHIVE)
        self.assertEqual(list(valid), list(MAINLINE)[1:])
        for n, edge in valid.items():
            target = ("native.selected" if n in search.STEPS else
                      "trials.Step" if n in publication.trials.BATCH else "route_pair")
            original = getattr(publication, target.split(".")[0])
            if "." in target:
                original = getattr(original, target.split(".")[1])

            def replacement(*args):
                name = args[0] if target == "native.selected" else args[-1].name
                return edge if name == n else original(*args)

            for field, bad in (("passed", False), ("confirmed", False), ("fresh", None)):
                with self.subTest(n=n, field=field), patch.object(edge, field, bad), \
                        patch("mainline_report." + target, side_effect=replacement), \
                        self.assertRaisesRegex(ValueError, "missing or failed admission"):
                    publication.validate_route(ARCHIVE)

    def test_combination_requires_failed_singles_and_checked_alternatives(self):
        for x in search.COMBOS:
            self.assertFalse(any(search.Edge(x, *row[1:]).passed for row in search.SINGLES[x]))
        for x, options in (search.SINGLES | search.COMBOS).items():
            pairs = [search.Edge(x, *row[1:]) for row in options]
            winner = max((p for p in pairs if p.passed and p.confirmed), key=lambda p: p.g, default=None)
            self.assertEqual(winner.b.name if winner else None, publication.NEXT.get(x))
        self.assertFalse(search.Edge("stream_64", "m08_stream", "endpoint", "recheck").passed)

    def test_tail_distribution_and_workspace(self):
        grid, full = 312, 312 * 6
        tail = 2048 - full
        step = (tail * 256 + grid - 1) // grid
        parts = Counter()
        for block in range(grid):
            start, end = block * step, min((block + 1) * step, tail * 256)
            for tile in set(i // 256 for i in range(start, end)):
                parts[tile] += 1
        self.assertEqual(Counter(parts.values()), {2: 43, 3: 133})
        self.assertEqual(tail * (3 * 8192 + 1) * 4, 17302208)
