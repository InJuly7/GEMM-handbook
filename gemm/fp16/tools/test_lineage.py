"""Regression tests for the signed, inclusive mainline cutoff."""
from unittest import TestCase

from lineage import verify_threshold


def edge(a, b):
    return {name: {"noise": 0.001, "rounds": [
        {"parent_us": [parent] * 3, "child_us": [child] * 3}
        for parent, child in ((100, a), (200, b))
    ]} for name in ("integer", "uniform")}


class ThresholdTest(TestCase):
    plan = {"step": {"parent": "base", "point": "work", "group": "mainline"}}

    def test_only_signed_gain_above_limit_passes(self):
        for a, b in [(99.5, 199), (100.5, 201), (99, 200), (100, 200), (105, 210)]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                verify_threshold(self.plan, {"step": edge(a, b)})
        verify_threshold(self.plan, {"step": edge(99.499999, 199)})

    def test_positive_mean_cannot_hide_a_noisy_case(self):
        cases = edge(99, 198)
        cases["integer"]["noise"] = 0.02
        with self.assertRaises(ValueError):
            verify_threshold(self.plan, {"step": cases})

    def test_measurements_and_exception_are_required(self):
        with self.assertRaises(ValueError):
            verify_threshold(self.plan, {})
        with self.assertRaises(ValueError):
            verify_threshold({"p09_ld_b": self.plan["step"]}, {"p09_ld_b": edge(104, 210)})
