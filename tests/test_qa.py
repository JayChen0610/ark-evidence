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
                quote="temperature 和 top_p 通常建议仅调整其中之一。",
                path=["Chat API"],
                chunk_id="demo",
            )
        }

    def test_dangling_or_unstructured_refs(self):
        for raw in ("无标注", "[0] 无依据", "[2] 编号不存在", "[1] 正常\n另一个未引用的断言"):
            with self.assertRaises(ValueError):
                parse_answer(raw, self.ref)

    def test_unknown_fields_numbers_urls_blocked(self):
        for raw in (
            "[1] 可设置为 555。",
            "[1] 带上 made_up 字段。",
            "[1] 请访问 https://example.com",
            "[1] 结论 [3]",
        ):
            with self.assertRaises(ValueError):
                parse_answer(raw, self.ref)

    def test_unsupported_and_missing(self):
        self.assertEqual(parse_answer("REFUSE", {})["action"], "refuse")
        self.assertEqual(parse_answer("CLARIFY", {})["action"], "clarify")
        self.assertEqual(screen_question("我收到 401，怎么办？")["action"], "clarify")
        self.assertEqual(screen_question("我这个账号还剩多少额度？")["action"], "refuse")

    def test_credentials_do_not_reach_retrieval_or_model(self):
        index, model = Mock(), Mock()
        sample = "x" * 36
        r = generate_draft("ARK_API_KEY=" + sample, index, model)
        self.assertEqual(r["reason"], "credential")
        self.assertNotIn(sample, str(r))
        index.retrieve.assert_not_called()
        model.assert_not_called()

    def test_recommendation_is_not_a_ban(self):
        r = parse_answer("[1] 不能同时调整 temperature 和 top_p。", self.ref)
        r.update(candidates=["demo"], attempts=1)
        self.assertEqual(check_support("如何设置", r)["action"], "refuse")

    def test_api_comparison_needs_both(self):
        r = parse_answer("[1] 通常建议调整其中之一。", self.ref)
        r.update(candidates=["demo"], attempts=1)
        self.assertEqual(check_support("Chat API 和 Responses API 的区别", r)["action"], "refuse")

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
        item["claims"][0]["text"] += "改动"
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
        model = Mock(return_value="[99999] 不存在")
        r = generate_draft("应如何限制成员权限？", index, model)
        self.assertEqual((model.call_count, r["action"], r["evidence"]), (2, "refuse", []))

    def test_forged_sources_fail(self):
        for k in ["quote", "url", "line", "path", "updated_at", "doc_id", "chunk_id"]:
            r = deepcopy(self.draft)
            r["evidence"][0][k] = 0 if k == "line" else "假"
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
        self.assertLess(md.index("## 依据"), md.index("## 结论"))
        self.assertIn("## 相关文档", md)
        self.assertIn("## 适用范围", md)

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
            ("请用 Windows PowerShell 设置当前用户的方舟 API Key", "Windows", "PowerShell", "user"),
            ("帮我用 Linux Bash 永久配置 ARK_API_KEY", "Linux", "Bash", "user"),
            ("Windows 系统级 CMD 帮我配置方舟密钥", "Windows", "CMD", "machine"),
            ("请为 macOS 的 Zsh 生成临时配置 ARK_API_KEY 的命令。", "macOS", "Zsh", "session"),
        ]
        for text, platform, shell, scope in cases:
            r = route_request(text)
            self.assertEqual(r["action"], "preview")
            self.assertEqual(r["trace"]["args"], dict(platform=platform, shell=shell, scope=scope))
            self.assertFalse(r["trace"]["executed"])

    def test_missing_and_conflicting_slots(self):
        from ark_evidence.qa.routing import route_request

        for text in (
            "帮我配置 macOS Zsh 的 ARK_API_KEY",
            "请为 Linux 或 macOS 生成 Bash 临时配置 ARK_API_KEY",
            "请给 Windows CMD 生成永久设置 ARK_API_KEY 的命令",
            "帮我生成临时和永久的 macOS Zsh 方舟密钥配置",
        ):
            self.assertEqual(route_request(text)["action"], "clarify")

    def test_credentials_precede_route(self):
        from ark_evidence.qa.routing import route_request

        r = route_request("请在 macOS Zsh 临时配置 ARK_API_KEY=" + "X" * 36)
        self.assertEqual(r["reason"], "credential")
        self.assertNotIn("trace", r)

    def test_preserve_document_questions(self):
        from ark_evidence.qa.routing import route_request

        for r in json.loads((RESULTS / "answers.json").read_text(encoding="utf-8"))["trials"]:
            self.assertEqual(route_request(r["question"]), screen_question(r["question"]))
