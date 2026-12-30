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
            ("API Key \u5728\u54ea\u914d\uff1f", "directory"),
            ("\u91c7\u6837\u6e29\u5ea6\u5728\u54ea\u4e2a\u7ae0\u8282\uff1f", "directory"),
            ("Base URL \u7684\u914d\u7f6e\u5165\u53e3", "directory"),
            (
                "Chat API \u7684 stream \u53c2\u6570\u600e\u4e48\u8bbe\uff1f\u9ed8\u8ba4\u662f\u4ec0\u4e48\uff1f",
                "parameter",
            ),
            ("temperature \u548c top_p \u80fd\u5426\u540c\u65f6\u8bbe\u7f6e\uff1f", None),
            ("\u4ec0\u4e48\u662f\u6d41\u5f0f\u8f93\u51fa\uff1f", None),
            ("\u63a8\u7406 API \u62a5\u9519\u600e\u4e48\u529e\uff1f", None),
        ):
            with self.subTest(question):
                self.assertEqual(catalog.route(question), expected)

    def test_missing_target_asks_for_name(self):
        for question in (
            "\u8fd9\u4e2a\u53c2\u6570\u600e\u4e48\u8bbe\uff1f",
            "\u53c2\u6570\u9ed8\u8ba4\u503c\u662f\u591a\u5c11\uff1f",
            "\u5728\u54ea\u914d\uff1f",
        ):
            with self.subTest(question):
                out = catalog.lookup(question, catalog.route(question))
                self.assertEqual(out["action"], "clarify")
                self.assertEqual(out["reason"], "missing_target")
                self.assertFalse(out["claims"])

    def test_unknown_fields_and_wrong_interfaces_are_not_substituted(self):
        for question in (
            "top_k \u53c2\u6570\u600e\u4e48\u8bbe\uff1f",
            "\u5047\u7684 stream_options.never_seen \u53c2\u6570\u9ed8\u8ba4\u503c\u662f\u591a\u5c11\uff1f",
            "my_temperature \u53c2\u6570\u600e\u4e48\u8bbe\uff1f",
            "Messages API \u7684 stream \u9ed8\u8ba4\u503c\u662f\u591a\u5c11\uff1f",
            "Responses API \u7684 top_p \u600e\u4e48\u8bbe\uff1f",
            "Chat API \u7684 previous_response_id \u600e\u4e48\u8bbe\uff1f",
            "API Key \u81ea\u52a8\u8f6e\u6362\u5728\u54ea\u914d\uff1f",
            "Coding Plan \u7684 Base URL \u5728\u54ea\u914d\uff1f",
        ):
            with self.subTest(question):
                out = catalog.lookup(question, catalog.route(question))
                self.assertEqual(out["action"], "refuse")
                self.assertFalse(out["evidence"])
                self.assertNotIn("default", out)

    def test_routing_without_a_target_does_not_open_the_corpus(self):
        with patch.object(catalog, "index", side_effect=AssertionError("unexpected index read")):
            self.assertEqual(
                catalog.lookup("\u5728\u54ea\u914d\uff1f", "directory")["action"], "clarify"
            )
            self.assertEqual(
                catalog.lookup("Coding Plan \u7684 Base URL \u5728\u54ea\u914d\uff1f", "directory")[
                    "action"
                ],
                "refuse",
            )

    def test_bad_choices_do_not_select_unrelated_fields(self):
        for bad in ("temperature", "../", 1):
            out = catalog.lookup("strict \u600e\u4e48\u8bbe\uff1f", "parameter", choice=bad)
            self.assertEqual(out["action"], "clarify")
            self.assertFalse(out["evidence"])
            self.assertEqual(
                {opt["id"] for opt in out["choices"]},
                {"response_format.json_schema.strict", "tools.function.strict"},
            )

    def test_guard_does_not_retain_credentials(self):
        sample = "sk-" + "a" * 30
        out = catalog.lookup("API Key \u5728\u54ea\u914d\uff1f " + sample, "directory")
        self.assertEqual(out["reason"], "credential")
        self.assertNotIn(sample, str(out))


@unittest.skipUnless(CHUNKS.is_file(), "requires the local snapshot")
class CatalogTests(unittest.TestCase):
    def test_each_parameter_can_be_looked_up_and_cited(self):
        for name, field in FIELDS.items():
            with self.subTest(name):
                out = catalog.lookup(f"{name} \u53c2\u6570\u600e\u4e48\u8bbe\uff1f", "parameter")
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
                    self.assertIn("\u9ed8\u8ba4\u503c " + field.default, header)

    def test_defaults_and_exceptions(self):
        for question, name, expected in (
            (
                "Chat API stream \u53c2\u6570\u600e\u4e48\u8bbe\uff1f\u9ed8\u8ba4\u662f\u4ec0\u4e48\uff1f",
                "stream",
                "false",
            ),
            ("Chat API \u91c7\u6837\u6e29\u5ea6\u600e\u4e48\u8c03\uff1f", "temperature", "1.0"),
            ("top-p \u600e\u4e48\u8bbe\uff1f", "top_p", "0.7"),
            (
                "\u6d41\u5f0f\u9009\u9879\u9ed8\u8ba4\u503c\u662f\u591a\u5c11\uff1f",
                "stream_options",
                "null",
            ),
            ("\u601d\u8003\u5f00\u5173\u9ed8\u8ba4\u503c\uff1f", "thinking.type", MODEL),
            ("tools[].function.strict \u600e\u4e48\u8bbe\uff1f", "tools.function.strict", MISSING),
            (
                "\u89c6\u9891\u7684 file_id \u600e\u4e48\u586b\uff1f",
                "messages.content.video_url.file_id",
                MISSING,
            ),
            (
                "Chat \u7684 include_usage \u600e\u4e48\u8bbe\u7f6e\uff1f",
                "stream_options.include_usage",
                "false",
            ),
        ):
            with self.subTest(question):
                out = catalog.lookup(question, catalog.route(question))
                self.assertEqual((out["parameter"], out["default"]), (name, expected))
        self.assertIn(
            "\u793a\u4f8b",
            catalog.lookup("\u6392\u961f\u65f6\u95f4\u600e\u4e48\u8bbe\uff1f", "parameter")[
                "default"
            ],
        )
        condition = catalog.lookup("tool_choice \u9ed8\u8ba4\u503c\uff1f", "parameter")["default"]
        self.assertIn("auto", condition)
        self.assertIn("none", condition)

    def test_disambiguate_with_original_query(self):
        question = "strict \u600e\u4e48\u8bbe\uff1f"
        options = catalog.lookup(question, "parameter")["choices"]
        self.assertEqual(len(options), 2)
        for opt in options:
            out = catalog.lookup(question, "parameter", choice=opt["id"])
            self.assertEqual(out["parameter"], opt["id"])
            expected = MISSING if opt["id"].startswith("tools.") else "false"
            self.assertEqual(out["default"], expected)
        question = "Windows CMD \u7684 ARK_API_KEY \u5728\u54ea\u914d\uff1f"
        options = catalog.lookup(question, "directory")["choices"]
        self.assertEqual(len(options), 2)
        for opt in options:
            out = catalog.lookup(question, "directory", choice=opt["id"])
            self.assertIn(opt["label"].split(" · ")[-1], out["section"])

    def test_sections_match_cited_path_and_url(self):
        for question, title, line in (
            (
                "API Key \u7684 IP \u767d\u540d\u5355\u5728\u54ea\u914d\uff1f",
                "\u7f16\u8f91\u6743\u9650",
                34,
            ),
            (
                "macOS Zsh \u7684\u6c38\u4e45\u73af\u5883\u53d8\u91cf\u5728\u54ea\u914d\uff1f",
                "\u6c38\u4e45\u914d\u7f6e",
                61,
            ),
            ("Base URL \u5728\u54ea\u914d\uff1f", "Base URL", 19),
            (
                "\u67e5\u76ee\u5f55 \u5e76\u884c\u5de5\u5177\u8c03\u7528",
                "\u5e76\u884c\u5de5\u5177\u8c03\u7528",
                1942,
            ),
            ("Chat API \u7684 temperature \u5728\u54ea\u914d\uff1f", "temperature", 1309),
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
                catalog.lookup("stream \u600e\u4e48\u8bbe\uff1f", "parameter")
