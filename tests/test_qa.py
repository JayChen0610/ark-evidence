"""Offline regression tests. No GPU, cloud access, key or model download required."""

import json
import os
import unittest
from copy import deepcopy
from io import BytesIO
from unittest.mock import Mock, patch

from ark_evidence.corpus.sources import DATA
from ark_evidence.qa.citation_report import audit_run, draft_signature, verify_citations
from ark_evidence.qa.configuration import (
    PLACEHOLDER,
    SCOPES,
    SHELLS,
    preview_configuration,
)
from ark_evidence.qa.generation import (
    generate_draft,
    parse_answer,
    render_markdown,
    screen_question,
)
from ark_evidence.qa.providers import ArkGenerator
from ark_evidence.qa.validation import check_support
from ark_evidence.retrieval.metrics import RESULTS, load_verified_corpus

HAS_DATA = (DATA / "processed" / "chunks.jsonl").is_file() and (DATA / "raw").is_dir()


class QAOffline(unittest.TestCase):
    def setUp(self):
        self.ref = {
            1: dict(
                quote="temperature \u548c top_p \u901a\u5e38\u5efa\u8bae\u4ec5\u8c03\u6574\u5176\u4e2d\u4e4b\u4e00\u3002",
                path=["Chat API"],
                chunk_id="demo",
            )
        }

    def test_dangling_or_unstructured_refs(self):
        for raw in (
            "\u65e0\u6807\u6ce8",
            "[0] \u65e0\u4f9d\u636e",
            "[2] \u7f16\u53f7\u4e0d\u5b58\u5728",
            "[1] \u6b63\u5e38\n\u53e6\u4e00\u4e2a\u672a\u5f15\u7528\u7684\u65ad\u8a00",
        ):
            with self.assertRaises(ValueError):
                parse_answer(raw, self.ref)

    def test_unknown_fields_numbers_urls_blocked(self):
        for raw in (
            "[1] \u53ef\u8bbe\u7f6e\u4e3a 555\u3002",
            "[1] \u5e26\u4e0a made_up \u5b57\u6bb5\u3002",
            "[1] \u8bf7\u8bbf\u95ee https://example.com",
            "[1] \u7ed3\u8bba [3]",
        ):
            with self.assertRaises(ValueError):
                parse_answer(raw, self.ref)

    def test_unsupported_and_missing(self):
        self.assertEqual(parse_answer("REFUSE", {})["action"], "refuse")
        self.assertEqual(parse_answer("CLARIFY", {})["action"], "clarify")
        self.assertEqual(
            screen_question("\u6211\u6536\u5230 401\uff0c\u600e\u4e48\u529e\uff1f")["action"],
            "clarify",
        )
        self.assertEqual(
            screen_question(
                "\u6211\u8fd9\u4e2a\u8d26\u53f7\u8fd8\u5269\u591a\u5c11\u989d\u5ea6\uff1f"
            )["action"],
            "refuse",
        )

    def test_credentials_do_not_reach_retrieval_or_model(self):
        index, model = Mock(), Mock()
        sample = "x" * 36
        r = generate_draft("ARK_API_KEY=" + sample, index, model)
        self.assertEqual(r["reason"], "credential")
        self.assertNotIn(sample, str(r))
        index.retrieve.assert_not_called()
        model.assert_not_called()

    def test_recommendation_is_not_a_ban(self):
        r = parse_answer(
            "[1] \u4e0d\u80fd\u540c\u65f6\u8c03\u6574 temperature \u548c top_p\u3002", self.ref
        )
        r.update(candidates=["demo"], attempts=1)
        self.assertEqual(check_support("\u5982\u4f55\u8bbe\u7f6e", r)["action"], "refuse")

    def test_api_comparison_needs_both(self):
        r = parse_answer(
            "[1] \u901a\u5e38\u5efa\u8bae\u8c03\u6574\u5176\u4e2d\u4e4b\u4e00\u3002", self.ref
        )
        r.update(candidates=["demo"], attempts=1)
        self.assertEqual(
            check_support("Chat API \u548c Responses API \u7684\u533a\u522b", r)["action"], "refuse"
        )

    def test_missing_ark_credentials(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            ArkGenerator()

    def test_mock_ark_only(self):
        response = BytesIO(json.dumps({"choices": [{"message": {"content": "REFUSE"}}]}).encode())
        with (
            patch.dict(os.environ, {"ARK_API_KEY": "dummy", "ARK_MODEL": "test-id"}),
            patch("ark_evidence.qa.providers.urlopen", return_value=response) as request,
        ):
            self.assertEqual(ArkGenerator()([{"role": "user", "content": "test"}]), "REFUSE")
            req = request.call_args.args[0]
            self.assertEqual(req.get_header("Authorization"), "Bearer dummy")
            self.assertEqual(json.loads(req.data)["model"], "test-id")
            self.assertNotIn(b"dummy", req.data)

    def test_tool_bad_inputs_never_echo_or_execute(self):
        for params, action in [
            (("macOS", "", "user"), "clarify"),
            (("Linux", "Bash", "machine"), "refuse"),
            (("Windows", "Zsh", "user"), "refuse"),
            (("macOS", "$(unknown)", "user"), "refuse"),
        ]:
            out = preview_configuration(*params)
            self.assertEqual(out["action"], action)
            self.assertFalse(out["trace"]["executed"])
            self.assertNotIn("commands", out)
            self.assertNotIn("$(unknown)", str(out))

    def test_changed_draft_invalidates_review(self):
        item = json.loads((RESULTS / "answers.json").read_text(encoding="utf-8"))["trials"][0]
        key = draft_signature(item)
        item["claims"][0]["text"] += "\u6539\u52a8"
        self.assertNotEqual(key, draft_signature(item))


@unittest.skipUnless(HAS_DATA, "requires the corpus")
class WithSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {r["chunk_id"]: r for r in load_verified_corpus()}
        cls.draft = json.loads((RESULTS / "answers.json").read_text(encoding="utf-8"))["trials"][0]

    def test_model_retried_once(self):
        index = Mock()
        index.retrieve.return_value = [self.rows[i] for i in self.draft["candidates"]]
        model = Mock(return_value="[99999] \u4e0d\u5b58\u5728")
        r = generate_draft(
            "\u5e94\u5982\u4f55\u9650\u5236\u6210\u5458\u6743\u9650\uff1f", index, model
        )
        self.assertEqual((model.call_count, r["action"], r["evidence"]), (2, "refuse", []))

    def test_forged_sources_fail(self):
        for k in ["quote", "url", "line", "path", "updated_at", "doc_id", "chunk_id"]:
            r = deepcopy(self.draft)
            r["evidence"][0][k] = 0 if k == "line" else "\u5047"
            with self.assertRaises(ValueError):
                verify_citations(r, self.rows)

    def test_source_dependency(self):
        with patch("ark_evidence.qa.configuration.load_guide", return_value={}):
            self.assertEqual(preview_configuration("macOS", "Zsh", "session")["reason"], "source")

    def test_all_supported_commands_in_sources(self):
        count = 0
        for p, ss in SHELLS.items():
            for h in ss:
                for scope in SCOPES:
                    if scope == "machine" and p != "Windows":
                        continue
                    r = preview_configuration(p, h, scope)
                    self.assertEqual(r["action"], "preview")
                    self.assertIn(PLACEHOLDER, r["commands"][0])
                    self.assertFalse(r["trace"]["executed"])
                    for command in r["commands"]:
                        self.assertIn(command, [e["quote"].strip() for e in r["evidence"]])
                    count += 1
        self.assertEqual(count, 18)

    def test_evidence_before_conclusions(self):
        md = render_markdown(self.draft)
        self.assertLess(md.index("## Evidence"), md.index("## Answer"))
        self.assertIn("## Related documents", md)
        self.assertIn("## Scope", md)

    def test_replay(self):
        data, checks = audit_run()
        t = checks["summary"]
        self.assertEqual(len(data["trials"]), 40)
        self.assertEqual((t["questions"], t["points"], t["boundary_count"]), (32, 40, 8))
        self.assertEqual(t["verified_lines"], sum(len(r["evidence"]) for r in data["trials"]))
        self.assertLessEqual(t["final_answers"], t["answers"])
        self.assertEqual(t["boundary_hit"], 8)


class ToolRouting(unittest.TestCase):
    @unittest.skipUnless(HAS_DATA, "requires the source snapshot")
    def test_extract_preview_slots(self):
        from ark_evidence.qa.routing import route_request

        cases = [
            (
                "\u8bf7\u7528 Windows PowerShell \u8bbe\u7f6e\u5f53\u524d\u7528\u6237\u7684\u65b9\u821f API Key",
                "Windows",
                "PowerShell",
                "user",
            ),
            (
                "\u5e2e\u6211\u7528 Linux Bash \u6c38\u4e45\u914d\u7f6e ARK_API_KEY",
                "Linux",
                "Bash",
                "user",
            ),
            (
                "Windows \u7cfb\u7edf\u7ea7 CMD \u5e2e\u6211\u914d\u7f6e\u65b9\u821f\u5bc6\u94a5",
                "Windows",
                "CMD",
                "machine",
            ),
            (
                "\u8bf7\u4e3a macOS \u7684 Zsh \u751f\u6210\u4e34\u65f6\u914d\u7f6e ARK_API_KEY \u7684\u547d\u4ee4\u3002",
                "macOS",
                "Zsh",
                "session",
            ),
        ]
        for text, platform, shell, scope in cases:
            r = route_request(text)
            self.assertEqual(r["action"], "preview")
            self.assertEqual(r["trace"]["args"], dict(platform=platform, shell=shell, scope=scope))
            self.assertFalse(r["trace"]["executed"])

    def test_missing_and_conflicting_slots(self):
        from ark_evidence.qa.routing import route_request

        for text in (
            "\u5e2e\u6211\u914d\u7f6e macOS Zsh \u7684 ARK_API_KEY",
            "\u8bf7\u4e3a Linux \u6216 macOS \u751f\u6210 Bash \u4e34\u65f6\u914d\u7f6e ARK_API_KEY",
            "\u8bf7\u7ed9 Windows CMD \u751f\u6210\u6c38\u4e45\u8bbe\u7f6e ARK_API_KEY \u7684\u547d\u4ee4",
            "\u5e2e\u6211\u751f\u6210\u4e34\u65f6\u548c\u6c38\u4e45\u7684 macOS Zsh \u65b9\u821f\u5bc6\u94a5\u914d\u7f6e",
        ):
            self.assertEqual(route_request(text)["action"], "clarify")

    def test_credentials_precede_route(self):
        from ark_evidence.qa.routing import route_request

        r = route_request("\u8bf7\u5728 macOS Zsh \u4e34\u65f6\u914d\u7f6e ARK_API_KEY=" + "X" * 36)
        self.assertEqual(r["reason"], "credential")
        self.assertNotIn("trace", r)

    def test_preserve_document_questions(self):
        from ark_evidence.qa.routing import route_request

        for r in json.loads((RESULTS / "answers.json").read_text(encoding="utf-8"))["trials"]:
            self.assertEqual(route_request(r["question"]), screen_question(r["question"]))
