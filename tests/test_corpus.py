import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ark_evidence.corpus.build import assemble_corpus, validate_chunk
from ark_evidence.corpus.chunking import split_document
from ark_evidence.corpus.sources import RAW, SLUGS, load_source, save_source


def split(markdown, slug="example"):
    meta = dict(doc_id=slug, title="\u6d4b\u8bd5", updated_at=None, url="local", fetched_at="now")
    lines = markdown.splitlines()
    rows = list(split_document(meta, lines, Counter()))
    for row in rows:
        validate_chunk(row, meta, lines)
    return rows


class StructuralTests(unittest.TestCase):
    def test_heading_in_code_is_not_a_section(self):
        text = "## \u73af\u5883\u53d8\u91cf\n### \u4e34\u65f6\u8bbe\u7f6e\n```bash\n# \u8fd9\u662f\u6ce8\u91ca\nexport ARK_API_KEY=placeholder\n```"
        (row,) = split(text)
        self.assertEqual(
            row["title_path"],
            ["\u6d4b\u8bd5", "\u73af\u5883\u53d8\u91cf", "\u4e34\u65f6\u8bbe\u7f6e"],
        )
        self.assertEqual(row["source_spans"], [[3, 6]])

    def test_short_paragraphs_merge_only_within_section(self):
        a = "\u5728\u5f53\u524d\u7ec8\u7aef\u8bbe\u7f6e\u73af\u5883\u53d8\u91cf\u540e\u751f\u6548\u3002"
        b = "\u7ec8\u7aef\u9000\u51fa\u540e\uff0c\u8be5\u4e34\u65f6\u8bbe\u7f6e\u5c06\u5931\u6548\uff0c\u8bf7\u52ff\u5c06\u660e\u6587\u5bc6\u94a5\u4e0a\u4f20\u81f3\u4ee3\u7801\u4ed3\u5e93\u3002"
        x, y = split(f"## \u4e00\n{a}\n\n{b}\n## \u4e8c\n{a}\n\n{b}")
        self.assertIn(a + "\n" + b, x["text"])
        self.assertNotEqual(x["chunk_id"], y["chunk_id"])

    def test_stable_id_after_unrelated_line_shift(self):
        doc = "## \u6807\u9898\n" + "\u53ef\u5b9a\u4f4d\u7684\u5185\u5bb9" * 10
        (x,) = split(doc)
        (y,) = split("\n\n" + doc)
        self.assertEqual(x["chunk_id"], y["chunk_id"])
        self.assertNotEqual(x["source_spans"], y["source_spans"])

    def test_incomplete_code_fails(self):
        with self.assertRaisesRegex(ValueError, "Unclosed code fence"):
            split("```python\nprint('no closing fence')")

    def test_table_width_mismatch_fails(self):
        with self.assertRaisesRegex(ValueError, "column count"):
            split("|a|b|\n|---|---|\n|bad|")

    def test_continuation_and_escaped_pipe(self):
        (row,) = split("|\u7cfb\u7edf|Shell|\n|---|---|\n|Unix|Bash\\|Zsh|\n| |PowerShell|")
        self.assertEqual(row["rows"][0]["Shell"], "Bash|Zsh")
        self.assertEqual(row["rows"][1]["\u7cfb\u7edf"], "")

    def test_missing_update_is_not_fetched_date_and_changed_source_fails(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            page = "<title>\u6d4b\u8bd5 - \u706b\u5c71\u65b9\u821f - \u706b\u5c71\u5f15\u64ce</title>https://docs.volcengine.com/docs/zh/ark/demo.md"
            save_source("demo", page, b"X" * 120, "now", path)
            self.assertIsNone(load_source("demo", path)[0]["updated_at"])
            (path / "demo.md").write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_source("demo", path)


@unittest.skipUnless(all((RAW / (s + ".md")).exists() for s in SLUGS), "requires source snapshots")
class ArkSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.report = assemble_corpus()

    def select(self, doc, *words):
        return [r for r in self.rows if r["doc_id"] == doc and all(w in r["text"] for w in words)]

    def test_count_ids_and_rebuild(self):
        self.assertTrue(200 <= len(self.rows) <= 500)
        self.assertEqual(len({r["chunk_id"] for r in self.rows}), len(self.rows))
        self.assertEqual((self.rows, self.report), assemble_corpus())

    def test_401_does_not_imply_one_error(self):
        self.assertGreaterEqual(
            len(self.select("error-codes", "\u63a8\u7406\u9519\u8bef\u7801", "401")), 2
        )
        (row,) = self.select(
            "error-codes", "\u63a8\u7406\u9519\u8bef\u7801", "AuthenticationError", "401"
        )
        self.assertIn("API Key", row["text"])
        self.assertEqual(row["rows"][0]["HTTP \u72b6\u6001\u7801"], "401")

    def test_no_inferred_status(self):
        (row,) = self.select("error-codes", "Seed World", "AuthenticationError")
        self.assertEqual(row["rows"][0]["\u9636\u6bb5"], "\u5ba2\u6237\u7aef\u5efa\u8fde")
        self.assertNotIn("401", row["text"])

    def test_api_specific_tool_ids(self):
        for api, key in [
            ("Chat", "tool_call_id"),
            ("Responses", "call_id"),
            ("Messages", "tool_use_id"),
        ]:
            (entry,) = self.select(
                "function-calling", "\u5e94\u7528\u56de\u586b\u7684\u7ed3\u679c", api + " API"
            )
            self.assertEqual(entry["rows"][0]["API"], api + " API")
            self.assertIn(
                "`" + key + "`", entry["rows"][0]["\u5e94\u7528\u56de\u586b\u7684\u7ed3\u679c"]
            )
            self.assertIn("\u7a7a Schema", entry["text"])

    def test_chat_and_responses_do_not_share_context_example(self):
        (row,) = self.select("text-generation", "\u591a\u8f6e\u5bf9\u8bdd", "previous_response_id")
        self.assertIn("Responses API", row["text"])
        self.assertNotIn("Chat API", row["text"])

    def test_opposite_strict_examples_stay_labeled(self):
        rows = self.select(
            "function-calling", "\u53ef\u9009\u53c2\u6570", "\u542f\u7528\u4e25\u683c\u6a21\u5f0f"
        )
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["kind"], "code")
            self.assertEqual(row["text"].count("\u542f\u7528\u4e25\u683c\u6a21\u5f0f"), 1)

    def test_bad_table_evidence_rejected(self):
        (row,) = self.select("error-codes", "Seed World", "AuthenticationError")
        meta, lines = load_source(row["doc_id"])
        with self.assertRaises(ValueError):
            validate_chunk(dict(row, text=row["text"] + " 401"), meta, lines)
