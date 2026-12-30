"""Read-only checks against the pinned Ark Markdown snapshot."""

import re
import unittest
from unittest.mock import patch

from ark_evidence.corpus.build import CHUNKS
from ark_evidence.lookup import catalog
from ark_evidence.lookup.fields import FIELDS, MISSING, MODEL
from ark_evidence.qa.generation import read_verified_source


class RoutingTests(unittest.TestCase):
    def test_route_specific_intents(self):
        for question, expected in (
            ("API Key 在哪配？", "directory"),
            ("采样温度在哪个章节？", "directory"),
            ("Base URL 的配置入口", "directory"),
            ("Chat API 的 stream 参数怎么设？默认是什么？", "parameter"),
            ("temperature 和 top_p 能否同时设置？", None),
            ("什么是流式输出？", None),
            ("推理 API 报错怎么办？", None),
        ):
            with self.subTest(question):
                self.assertEqual(catalog.route(question), expected)

    def test_missing_target_asks_for_name(self):
        for question in ("这个参数怎么设？", "参数默认值是多少？", "在哪配？"):
            with self.subTest(question):
                out = catalog.lookup(question, catalog.route(question))
                self.assertEqual(out["action"], "clarify")
                self.assertEqual(out["reason"], "missing_target")
                self.assertFalse(out["claims"])

    def test_unknown_fields_and_wrong_interfaces_are_not_substituted(self):
        for question in (
            "top_k 参数怎么设？",
            "假的 stream_options.never_seen 参数默认值是多少？",
            "my_temperature 参数怎么设？",
            "Messages API 的 stream 默认值是多少？",
            "Responses API 的 top_p 怎么设？",
            "Chat API 的 previous_response_id 怎么设？",
            "API Key 自动轮换在哪配？",
            "Coding Plan 的 Base URL 在哪配？",
        ):
            with self.subTest(question):
                out = catalog.lookup(question, catalog.route(question))
                self.assertEqual(out["action"], "refuse")
                self.assertFalse(out["evidence"])
                self.assertNotIn("default", out)

    def test_routing_without_a_target_does_not_open_the_corpus(self):
        with patch.object(catalog, "index", side_effect=AssertionError("unexpected index read")):
            self.assertEqual(catalog.lookup("在哪配？", "directory")["action"], "clarify")
            self.assertEqual(
                catalog.lookup("Coding Plan 的 Base URL 在哪配？", "directory")["action"], "refuse"
            )

    def test_bad_choices_do_not_select_unrelated_fields(self):
        for bad in ("temperature", "../", 1):
            out = catalog.lookup("strict 怎么设？", "parameter", choice=bad)
            self.assertEqual(out["action"], "clarify")
            self.assertFalse(out["evidence"])
            self.assertEqual(
                {opt["id"] for opt in out["choices"]},
                {"response_format.json_schema.strict", "tools.function.strict"},
            )

    def test_guard_does_not_retain_credentials(self):
        sample = "sk-" + "a" * 30
        out = catalog.lookup("API Key 在哪配？ " + sample, "directory")
        self.assertEqual(out["reason"], "credential")
        self.assertNotIn(sample, str(out))


@unittest.skipUnless(CHUNKS.is_file(), "requires the local snapshot")
class CatalogTests(unittest.TestCase):
    def test_each_parameter_can_be_looked_up_and_cited(self):
        for name, field in FIELDS.items():
            with self.subTest(name):
                out = catalog.lookup(f"{name} 参数怎么设？", "parameter")
                self.assertEqual(out["action"], "answer")
                self.assertEqual(out["parameter"], name)
                self.assertEqual(out["default"], field.default)
                source, lines = read_verified_source(field.doc)
                self.assertEqual(out["url"], source["url"])
                for ref in out["claims"][0]["refs"]:
                    self.assertIn(ref, range(1, len(out["evidence"]) + 1))
                for item in out["evidence"]:
                    self.assertEqual(item["quote"], lines[item["line"] - 1])
                    self.assertEqual(item["doc_id"], field.doc)
                if re.fullmatch(r"true|false|null|[\d.]+", field.default):
                    header = out["evidence"][0]["quote"]
                    self.assertIn("默认值 " + field.default, header)

    def test_defaults_and_exceptions(self):
        for question, name, expected in (
            ("Chat API stream 参数怎么设？默认是什么？", "stream", "false"),
            ("Chat API 采样温度怎么调？", "temperature", "1.0"),
            ("top-p 怎么设？", "top_p", "0.7"),
            ("流式选项默认值是多少？", "stream_options", "null"),
            ("思考开关默认值？", "thinking.type", MODEL),
            ("tools[].function.strict 怎么设？", "tools.function.strict", MISSING),
            ("视频的 file_id 怎么填？", "messages.content.video_url.file_id", MISSING),
            ("Chat 的 include_usage 怎么设置？", "stream_options.include_usage", "false"),
        ):
            with self.subTest(question):
                out = catalog.lookup(question, catalog.route(question))
                self.assertEqual((out["parameter"], out["default"]), (name, expected))
        self.assertIn("示例", catalog.lookup("排队时间怎么设？", "parameter")["default"])
        condition = catalog.lookup("tool_choice 默认值？", "parameter")["default"]
        self.assertIn("auto", condition)
        self.assertIn("none", condition)

    def test_disambiguate_with_original_query(self):
        question = "strict 怎么设？"
        options = catalog.lookup(question, "parameter")["choices"]
        self.assertEqual(len(options), 2)
        for opt in options:
            out = catalog.lookup(question, "parameter", choice=opt["id"])
            self.assertEqual(out["parameter"], opt["id"])
            expected = MISSING if opt["id"].startswith("tools.") else "false"
            self.assertEqual(out["default"], expected)
        question = "Windows CMD 的 ARK_API_KEY 在哪配？"
        options = catalog.lookup(question, "directory")["choices"]
        self.assertEqual(len(options), 2)
        for opt in options:
            out = catalog.lookup(question, "directory", choice=opt["id"])
            self.assertIn(opt["label"].split(" · ")[-1], out["section"])

    def test_sections_match_cited_path_and_url(self):
        for question, title, line in (
            ("API Key 的 IP 白名单在哪配？", "编辑权限", 34),
            ("macOS Zsh 的永久环境变量在哪配？", "永久配置", 61),
            ("Base URL 在哪配？", "Base URL", 19),
            ("查目录 并行工具调用", "并行工具调用", 1942),
            ("Chat API 的 temperature 在哪配？", "temperature", 1309),
        ):
            with self.subTest(question):
                out = catalog.lookup(question, catalog.route(question))
                first = out["evidence"][0]
                self.assertEqual(out["section"], " → ".join(first["path"]))
                self.assertEqual(first["line"], line)
                self.assertIn(title, out["section"])
                self.assertEqual(out["url"], first["url"])

    def test_changed_revision_cannot_reuse_card(self):
        meta, lines = read_verified_source("chat-api")
        mismatch = (dict(meta, sha256="different"), lines)
        with patch.object(catalog, "read_verified_source", return_value=mismatch):
            with self.assertRaisesRegex(ValueError, "source revision"):
                catalog.lookup("stream 怎么设？", "parameter")
