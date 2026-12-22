import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ark_evidence.corpus.build import assemble_corpus, validate_chunk
from ark_evidence.corpus.chunking import split_document
from ark_evidence.corpus.sources import RAW, SLUGS, load_source, save_source


def split(markdown, slug="example"):
    meta = dict(doc_id=slug, title="测试", updated_at=None, url="local", fetched_at="now")
    lines = markdown.splitlines()
    rows = list(split_document(meta, lines, Counter()))
    for row in rows:
        validate_chunk(row, meta, lines)
    return rows


class StructuralTests(unittest.TestCase):
    def test_heading_in_code_is_not_a_section(self):
        text = "## 环境变量\n### 临时设置\n```bash\n# 这是注释\nexport ARK_API_KEY=placeholder\n```"
        (row,) = split(text)
        self.assertEqual(row["title_path"], ["测试", "环境变量", "临时设置"])
        self.assertEqual(row["source_spans"], [[3, 6]])

    def test_short_paragraphs_merge_only_within_section(self):
        a = "在当前终端设置环境变量后生效。"
        b = "终端退出后，该临时设置将失效，请勿将明文密钥上传至代码仓库。"
        x, y = split(f"## 一\n{a}\n\n{b}\n## 二\n{a}\n\n{b}")
        self.assertIn(a + "\n" + b, x["text"])
        self.assertNotEqual(x["chunk_id"], y["chunk_id"])

    def test_stable_id_after_unrelated_line_shift(self):
        doc = "## 标题\n" + "可定位的内容" * 10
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
        (row,) = split("|系统|Shell|\n|---|---|\n|Unix|Bash\\|Zsh|\n| |PowerShell|")
        self.assertEqual(row["rows"][0]["Shell"], "Bash|Zsh")
        self.assertEqual(row["rows"][1]["系统"], "")

    def test_missing_update_is_not_fetched_date_and_changed_source_fails(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            page = "<title>测试 - 火山方舟 - 火山引擎</title>https://docs.volcengine.com/docs/zh/ark/demo.md"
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
        self.assertGreaterEqual(len(self.select("error-codes", "推理错误码", "401")), 2)
        (row,) = self.select("error-codes", "推理错误码", "AuthenticationError", "401")
        self.assertIn("API Key", row["text"])
        self.assertEqual(row["rows"][0]["HTTP 状态码"], "401")

    def test_no_inferred_status(self):
        (row,) = self.select("error-codes", "Seed World", "AuthenticationError")
        self.assertEqual(row["rows"][0]["阶段"], "客户端建连")
        self.assertNotIn("401", row["text"])

    def test_api_specific_tool_ids(self):
        for api, key in [
            ("Chat", "tool_call_id"),
            ("Responses", "call_id"),
            ("Messages", "tool_use_id"),
        ]:
            (entry,) = self.select("function-calling", "应用回填的结果", api + " API")
            self.assertEqual(entry["rows"][0]["API"], api + " API")
            self.assertIn("`" + key + "`", entry["rows"][0]["应用回填的结果"])
            self.assertIn("空 Schema", entry["text"])

    def test_chat_and_responses_do_not_share_context_example(self):
        (row,) = self.select("text-generation", "多轮对话", "previous_response_id")
        self.assertIn("Responses API", row["text"])
        self.assertNotIn("Chat API", row["text"])

    def test_opposite_strict_examples_stay_labeled(self):
        rows = self.select("function-calling", "可选参数", "启用严格模式")
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["kind"], "code")
            self.assertEqual(row["text"].count("启用严格模式"), 1)

    def test_bad_table_evidence_rejected(self):
        (row,) = self.select("error-codes", "Seed World", "AuthenticationError")
        meta, lines = load_source(row["doc_id"])
        with self.assertRaises(ValueError):
            validate_chunk(dict(row, text=row["text"] + " 401"), meta, lines)
