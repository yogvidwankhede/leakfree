import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from leakfree import report


class ReportTests(unittest.TestCase):
    def test_render_replaces_only_the_marked_block(self):
        text = "a\n<!-- results:t -->\nold\n<!-- /results:t -->\nb\n"
        self.assertEqual("a\n<!-- results:t -->\nnew\n<!-- /results:t -->\nb\n",
                         report.render(text, {"t": "new"}))

    def test_unknown_marker_is_an_error(self):
        with self.assertRaises(KeyError):
            report.render("<!-- results:zzz -->\n<!-- /results:zzz -->", {})

    def test_committed_documents_match_committed_results(self):
        root = Path(__file__).resolve().parent.parent
        tables = report.tables(root / "results")
        for name in report.DOCUMENTS:
            text = (root / name).read_text()
            self.assertEqual(text, report.render(text, tables), f"{name}: run python -m leakfree.report")

    def test_committed_figure_matches_committed_results(self):
        root = Path(__file__).resolve().parent.parent
        self.assertEqual((root / report.FIGURE).read_text(), report.figure(root / "results"),
                         f"{report.FIGURE}: run python -m leakfree.report")

    def test_figure_draws_every_scenario_for_both_models(self):
        svg = report.figure(Path(__file__).resolve().parent.parent / "results")
        ElementTree.fromstring(svg)  # well formed
        for name in report.LEAKS + report.PIPELINE:
            self.assertIn(f">{name}<", svg)
        self.assertEqual(svg.count('class="bar"'), 2 * len(report.LEAKS + report.PIPELINE))


if __name__ == "__main__":
    unittest.main()
