"""Offline checks for the review page. Only the optional smoke test requires Node.js."""

import json
import re
import shutil
import subprocess
import unittest
from hashlib import sha256

from ark_evidence.paths import ROOT

PAGE = (ROOT / "ark_evidence/lookup/review.html").read_text(encoding="utf-8")
SCRIPT = PAGE.split("<script>", 1)[1].split("</script>", 1)[0]


class ReviewTests(unittest.TestCase):
    def test_template(self):
        self.assertEqual(PAGE.count("__REVIEW_DATA__"), 1)
        ids = re.findall(r'\sid="([^"]+)"', PAGE)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(set(re.findall(r"\$\('([^']+)'\)", SCRIPT)).difference(ids))
        self.assertNotIn("innerHTML", SCRIPT)
        self.assertNotIn("fetch(", SCRIPT)

    @unittest.skipUnless(shutil.which("node"), "Optional JS smoke test requires Node.js.")
    def test_blind_review_and_backup(self):
        # Synthetic fixtures exist only in memory and never reach a browser's local storage.
        rows = [
            {
                "id": f"example{i}",
                "question": "Example",
                "expected": "answer",
                "action": "answer",
                "point": "hidden-point",
                "judge": {"score": score, "reason": "hidden-reason"},
                "claims": [{"text": "Claim", "refs": [1]}],
                "evidence": [{"url": "javascript:alert(1)", "quote": "<b>Source</b>"}],
            }
            for i, score in enumerate([1, 0, 1, None])
        ]
        raw = json.dumps(rows, separators=(",", ":"), ensure_ascii=False)
        batch = sha256(raw.encode()).hexdigest()
        smoke_test = r"""
const assert = require('node:assert/strict');
const crypto = require('node:crypto').webcrypto;
const elements = new Map(), saved = new Map();
const localStorage = {
  getItem: k => saved.get(k) ?? null,
  setItem: (k, v) => saved.set(k, v)
};
class Element {
  constructor() {
    this.classList = {add(){}, remove(){}};
    this.children = [];
  }
  setAttribute(k,v) { this[k] = v; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children = items; }
  get childElementCount() { return this.children.length; }
  focus() {}
  scrollIntoView() {}
}
const document = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  },
  createElement() { return new Element(); }
};
document.getElementById('data').textContent = process.argv[1];
if (!globalThis.crypto) globalThis.crypto = crypto;
__REVIEW_SCRIPT__
(async () => {
  await init();
  assert.equal(dataset, process.argv[2]);
  assert.equal(saved.size, 0);
  assert.ok($('switch').disabled && $('compare').hidden && $('calibration').hidden);
  assert.ok(reviews.every(r => r.score === null));
  assert.ok(!sourceBlock(rows[0].evidence[0], 0, false).children[0].children[1].href);
  $('pass').onclick();
  $('clear').onclick();
  assert.equal(reviews[0].score, null);
  $('fail').onclick();
  $('note').value = '=unsafe()';
  $('note').oninput();
  assert.equal(backup().summary.agreement, null);
  const partial = csvFor(rows, reviews, dataset);
  assert.ok(!partial.includes('hidden-') && partial.includes("'=unsafe()"));
  await init();
  assert.equal(current, 1);
  const b = JSON.parse(saved.get(key));
  assert.deepEqual(verifyBackup(b, rows, dataset), reviews);
  assert.throws(() => verifyBackup(b, rows, dataset + 'other'));
  b.reviews[0].score = '0';
  assert.throws(() => verifyBackup(b, rows, dataset));
  for (let j=1; j<rows.length; j++) {
    assert.equal(current, j);
    $('pass').onclick();
    if (j+1 < rows.length) $('advance').onclick();
  }
  assert.deepEqual(backup().summary, {
    total:4, reviewed:4, comparable:3, agree:1,
    false_pass:1, false_fail:1, agreement:1/3
  });
  assert.ok(csvFor(rows, reviews, dataset).includes('hidden-reason'));
  $('filter').value = 'different';
  $('switch').onclick();
  assert.equal($('results').childElementCount, 2);
  $('switch').onclick();
  assert.equal($('compare').hidden, false);
})().catch(e => { console.error(e); process.exitCode = 1; });
"""
        smoke_test = smoke_test.replace("__REVIEW_SCRIPT__", SCRIPT.split("init().catch", 1)[0])
        result = subprocess.run(
            ["node", "-e", smoke_test, raw, batch], capture_output=True, text=True, timeout=20
        )
        self.assertEqual(result.returncode, 0, result.stderr)
