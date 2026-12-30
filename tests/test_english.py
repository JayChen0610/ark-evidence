"""Verify the public display layer independently of the model and frozen source text."""

import csv
import json
import re
import unittest
from xml.etree import ElementTree

from ark_evidence.english import SOURCE, gloss
from ark_evidence.lookup.curve import tradeoff_chart
from ark_evidence.lookup.experiment import OUT, key, questions
from ark_evidence.lookup.quality import settings
from ark_evidence.paths import RESULTS, ROOT


class DisplayTests(unittest.TestCase):
    def test_glosses_do_not_change_evaluation_inputs(self):
        for split in ("dev", "test", "blind", "acceptance"):
            cases = questions(split)
            translated = gloss(cases)
            run = json.loads((OUT / f"{split}-A-3-final.json").read_text())
            self.assertEqual(key(cases), run["questions_hash"])
            for source, display in zip(cases, translated, strict=True):
                self.assertEqual(source["gold"], display["gold"])
                self.assertNotRegex(display["question"], SOURCE)
                self.assertNotRegex(display["point"], SOURCE)

    def test_reports_and_tables(self):
        for name, count in [
            ("review-comparison", 36),
            ("tool-replay", 74),
            ("case-details", 528),
            ("validation-comparison", 96),
        ]:
            file = OUT / f"{name}.csv"
            with file.open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), count)
        for file in [*OUT.glob("*.csv"), *OUT.glob("*.html"), *RESULTS.glob("*.html")]:
            with self.subTest(file=file.name):
                self.assertIsNone(SOURCE.search(file.read_text(encoding="utf-8")))

    def test_curve_matches_the_measured_sweep(self):
        rows = json.loads((OUT / "combined-sweep.json").read_text())
        svg = (OUT / "tradeoff.svg").read_text(encoding="utf-8")
        self.assertEqual(svg, tradeoff_chart(rows, settings()["threshold"]))
        self.assertIn(
            "polyline", {tag.tag.split("}")[-1] for tag in ElementTree.fromstring(svg).iter()}
        )

    def test_local_document_links(self):
        for file in ROOT.glob("*.md"):
            text = file.read_text(encoding="utf-8")
            self.assertNotRegex(text, SOURCE)
            for target in re.findall(r"\]\(([^)]+)\)", text):
                path = target.split("#", 1)[0]
                if path and "://" not in path:
                    self.assertTrue((file.parent / path).exists(), target)
