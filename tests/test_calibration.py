"""Ensure the published comparison is reproducible without private browser data."""

import csv
import json
import re
import shutil
import subprocess
import unittest
from copy import deepcopy
from hashlib import sha256

from ark_evidence.lookup.calibration import RECORD, compare, extract, fingerprint
from ark_evidence.paths import RESULTS

OUT = RESULTS / "evaluation"


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads((OUT / "review-sample.json").read_text())
        cls.record = json.loads(RECORD.read_text())

    def test_matches_export_and_summary(self):
        actual = compare(self.rows, self.record)
        self.assertEqual(actual, json.loads((OUT / "summary.json").read_text())["calibration"])
        self.assertEqual(actual["agreement"], 33 / 36)
        self.assertEqual((actual["both_pass"], actual["both_fail"]), (29, 4))
        self.assertEqual((actual["false_pass"], actual["false_fail"]), (0, 3))
        self.assertEqual(actual["disagreements"], ["F25", "H25", "H37"])
        self.assertEqual(actual["action_conflicts"], ["D02", "D16", "H03", "H17", "H20"])
        self.assertTrue(all(set(x) == {"id", "score"} for x in self.record["reviews"]))

    def test_rejects_modified_answer_or_score(self):
        for key in ("message", "question"):
            rows = deepcopy(self.rows)
            rows[0][key] += "!"
            with self.assertRaises(ValueError):
                compare(rows, self.record)
        bad = deepcopy(self.record)
        bad["reviews"][0]["score"] ^= 1
        with self.assertRaises(ValueError):
            compare(self.rows, bad)

    def test_rejects_duplicate_missing_or_malformed_votes(self):
        reviews = self.record["reviews"]
        for broken in [
            reviews[:-1],
            reviews[::-1],
            [reviews[1], *reviews[1:]],
            *[[dict(reviews[0], score=s), *reviews[1:]] for s in [True, None, "1", 2]],
        ]:
            with self.assertRaises(ValueError):
                compare(self.rows, dict(self.record, reviews=broken))

    def test_import_strips_private_fields_and_preserves_scores(self):
        rows = [dict(id="x", expected="refuse", action="answer", judge={"score": 1})]
        vote = dict(id="x", score=0, note="private", updated_at="2026-12-29T01:01:00Z")
        backup = dict(
            schema="ark-review-v1",
            dataset=fingerprint(rows),
            reviews=[vote],
            exported_at="2026-12-29T02:00:00Z",
            summary=dict(
                total=1, reviewed=1, comparable=1, agree=0, false_pass=1, false_fail=0, agreement=0
            ),
        )
        raw = json.dumps(backup).encode()
        record = extract(rows, raw)
        self.assertEqual(record["reviews"], [{"id": "x", "score": 0}])
        self.assertEqual(record["source_sha256"], sha256(raw).hexdigest())
        self.assertNotIn("private", json.dumps(record))
        self.assertEqual(compare(rows, record)["false_pass"], 1)
        for wrong in [
            dict(schema="unknown"),
            dict(exported_at="2026-12-28T02:00:00Z"),
            dict(reviews=[dict(vote, updated_at=None)]),
            dict(summary={}),
        ]:
            with self.assertRaises(ValueError):
                extract(rows, json.dumps(dict(backup, **wrong)).encode())

    def test_csv_keeps_review_and_final_separate(self):
        with (OUT / "review-comparison.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([x["ID"] for x in rows], [r["id"] for r in self.rows])
        for item, vote, row in zip(rows, self.record["reviews"], self.rows, strict=True):
            self.assertEqual(item["Human"], ["Fail", "Pass"][vote["score"]])
            self.assertEqual(item["Model"], ["Fail", "Pass"][row["judge"]["score"]])
            if item["Comparison"] != "Agree":
                self.assertEqual(
                    (item["Reviewed action"], item["Final action"]), ("Answer", "Refuse")
                )
        self.assertEqual(
            sorted(x["ID"] for x in rows if x["Final verdict"] == "Fail"), ["H17", "H20"]
        )

    @unittest.skipUnless(shutil.which("node"), "Optional report smoke test requires Node.js")
    def test_report_filters_and_links(self):
        page = (OUT / "report.html").read_text()
        ids = re.findall(r'\sid="([^"]+)"', page)
        self.assertEqual(len(ids), len(set(ids)))
        script = page.split("<script>", 1)[1].split("</script>", 1)[0]
        data = page.split('type="application/json">', 1)[1].split("</script>", 1)[0]
        self.assertFalse(set(re.findall(r"\$\('([^']+)'\)", script)).difference(ids))
        setup = """
const assert=require("node:assert/strict"),location={protocol:"file:"};
class Element {
  constructor(){this.children=[];this.clientWidth=700}
  setAttribute(k,v){this[k]=v}
  append(...items){this.children.push(...items)}
  replaceChildren(...items){this.children=items}
  click(){this.onclick()}
}
const elements={},document={getElementById:k=>elements[k]??=new Element(),
   createElement:()=>new Element(),createElementNS:()=>new Element()};
class ResizeObserver {observe(){}}
document.getElementById("data").textContent=require("fs").readFileSync(0,"utf8");
for(const [k,v] of Object.entries({phase:"cases",filter:"all",calFilter:"dif"}))
 document.getElementById(k).value=v;
"""
        check = """
assert.equal($('calBody').hidden,false);
assert.equal($('batchNotes').hidden,false);
assert.match($('calLink').textContent,/91[.]7%/);
assert.equal($('calRows').children.length,3);
for(const [kind,count] of Object.entries({dif:3,conflict:5,failed:4,all:36})){
  $('calFilter').value=kind;
  $('calFilter').onchange();
  assert.equal($('calRows').children.length,count);
}
assert.equal($('cases').children.length,48);
$('phase').value="original";$('filter').value="wrong";$('filter').onchange();
assert.equal($('cases').children.length,5);
"""
        subprocess.run(["node", "-e", setup + script + check], input=data, text=True, check=True)
