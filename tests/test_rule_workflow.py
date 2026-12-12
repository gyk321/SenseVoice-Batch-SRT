from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sensevoice_batch.candidate_mining import (  # noqa: E402
    Cue,
    _classify_candidates,
    _english_candidates,
    _format_candidates,
    _target_candidates,
    _unsupervised_candidates,
    mine_srt_files,
)
from sensevoice_batch.llm_rule_judge import (  # noqa: E402
    _build_request_body,
    _extract_json_array,
    _extract_json_object,
    _request_batch,
    _SchemaUnsupportedError,
    judge_candidates,
)
from sensevoice_batch.postprocess import (  # noqa: E402
    add_ignored_candidates,
    load_ignored_candidates,
    load_postprocess_rules,
    merge_postprocess_rules,
    rollback_last_merge,
)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_srt(path: Path, texts: list[str]) -> None:
    blocks = []
    for index, text in enumerate(texts, 1):
        start = f"00:00:{index - 1:02d},000"
        end = f"00:00:{index:02d},000"
        blocks.append(
            f"{index}\n{start} --> {end}\n{text}\n"
        )
    path.write_text("\n".join(blocks), encoding="utf-8")


class CandidateClassificationTests(unittest.TestCase):
    def test_dictionary_guard_and_generated_word_tiers(self) -> None:
        cues = [
            Cue("sample.srt", 1, "00:00:00,000", "今天直播间很热闹"),
            Cue("sample.srt", 2, "00:00:01,000", "尖勾传媒来了"),
            Cue("sample.srt", 3, "00:00:02,000", "皇叔来了"),
            Cue("sample.srt", 4, "00:00:03,000", "值播间开播"),
        ]
        targets = ["值播间", "直播间", "尖沟传媒", "黄叔"]
        target_candidates = _target_candidates(cues, targets)
        review, draft = _classify_candidates(
            target_candidates,
            _unsupervised_candidates(cues),
            _english_candidates(cues),
            _format_candidates(cues)[0],
            _format_candidates(cues)[1],
            targets,
            cues,
        )
        by_wrong = {item["wrong"]: item for item in review}
        self.assertEqual(by_wrong["直播间"]["tier"], "B")
        self.assertEqual(by_wrong["值播间"]["tier"], "A")
        self.assertEqual(by_wrong["尖勾传媒"]["tier"], "A")
        self.assertEqual(by_wrong["皇叔"]["tier"], "B")
        self.assertFalse(by_wrong["尖勾传媒"]["in_dictionary"])
        self.assertTrue(by_wrong["直播间"]["in_dictionary"])
        self.assertRegex(
            by_wrong["尖勾传媒"]["id"],
            r"^cand_\d{3}$",
        )
        self.assertIn("samples", by_wrong["尖勾传媒"])
        self.assertTrue(by_wrong["尖勾传媒"]["approved"])
        self.assertIn(
            {
                "pattern": "尖勾传媒",
                "replacement": "尖沟传媒",
                "regex": False,
            },
            draft,
        )

    def test_high_confidence_english_case_is_tier_a(self) -> None:
        cues = [
            Cue("sample.srt", index, "00:00:00,000", "OpenAI")
            for index in range(1, 6)
        ] + [
            Cue("sample.srt", index, "00:00:00,000", "openai")
            for index in range(6, 8)
        ]
        english = _english_candidates(cues)
        review, _draft = _classify_candidates(
            [],
            [],
            english,
            [],
            [],
            [],
            cues,
        )
        case_rows = [
            item
            for item in review
            if item["category"] == "english_case"
        ]
        self.assertEqual(len(case_rows), 1)
        self.assertEqual(case_rows[0]["tier"], "A")
        self.assertTrue(case_rows[0]["rule"]["regex"])


class IgnoreListAndReadOnlyTests(unittest.TestCase):
    def test_no_rules_path_keeps_mining_fully_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            srt_path = root / "sample.srt"
            _write_srt(srt_path, ["尖勾传媒来了"])
            before = srt_path.read_bytes()
            result = mine_srt_files(
                [srt_path],
                None,
                ["尖沟传媒"],
                root / "audit",
            )
            self.assertEqual(before, srt_path.read_bytes())
            self.assertFalse(
                (root / "postprocess_rules.json").exists()
            )
            self.assertFalse(
                (root / "ignored_candidates.json").exists()
            )
            self.assertTrue(Path(result["output_dir"]).is_dir())

    def test_missing_rules_path_does_not_block_mining(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            srt_path = root / "sample.srt"
            _write_srt(srt_path, ["尖勾传媒来了"])
            configured_rules = root / "future" / "rules.json"
            result = mine_srt_files(
                [srt_path],
                configured_rules,
                ["尖沟传媒"],
                root / "audit",
            )
            self.assertFalse(configured_rules.exists())
            self.assertEqual(
                result["rules_path"],
                str(configured_rules.resolve()),
            )
            self.assertTrue(
                result["review_candidates"][0]["samples"]
            )

    def test_samples_keep_original_srt_text(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            srt_path = root / "sample.srt"
            _write_srt(srt_path, ["旧词 皇叔来了"])
            rules_path = root / "rules.json"
            _write_json(
                rules_path,
                {
                    "rules": [
                        {
                            "pattern": "旧词",
                            "replacement": "新词",
                            "regex": False,
                        }
                    ]
                },
            )
            result = mine_srt_files(
                [srt_path],
                rules_path,
                ["黄叔"],
                root / "audit",
            )
            candidate = next(
                item
                for item in result["review_candidates"]
                if item["wrong"] == "皇叔"
            )
            self.assertEqual(
                candidate["samples"][0]["text"],
                "旧词 皇叔来了",
            )

    def test_ignored_pair_is_skipped_without_touching_srt(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            srt_path = root / "sample.srt"
            srt_text = (
                "1\n00:00:00,000 --> 00:00:01,000\n"
                "尖勾传媒来了\n\n"
                "2\n00:00:01,000 --> 00:00:02,000\n"
                "尖勾传媒又来了\n"
            )
            srt_path.write_text(srt_text, encoding="utf-8")
            before = srt_path.read_bytes()
            rules_path = root / "postprocess_rules.json"
            _write_json(rules_path, {"rules": []})
            _write_json(
                root / "ignored_candidates.json",
                {
                    "ignored": [
                        {
                            "candidate": "尖勾传媒",
                            "target": "尖沟传媒",
                        }
                    ]
                },
            )
            result = mine_srt_files(
                [srt_path],
                rules_path,
                ["尖沟传媒"],
                root / "audit",
            )
            self.assertEqual(before, srt_path.read_bytes())
            self.assertGreaterEqual(
                result["ignored_filtered_count"],
                1,
            )
            self.assertFalse(
                any(
                    item["wrong"] == "尖勾传媒"
                    for item in result["review_candidates"]
                )
            )

    def test_ignored_list_add_is_persistent_and_deduplicated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rules_path = root / "postprocess_rules.json"
            _write_json(rules_path, {"rules": []})
            item = {
                "wrong": "皇叔",
                "suggested": "黄叔",
            }
            first = add_ignored_candidates(rules_path, [item])
            second = add_ignored_candidates(rules_path, [item])
            self.assertEqual(first["added"], 1)
            self.assertEqual(second["added"], 0)
            self.assertEqual(
                load_ignored_candidates(rules_path),
                {("皇叔", "黄叔")},
            )


class MergeAndRollbackTests(unittest.TestCase):
    def test_merge_deduplicates_and_sorts_before_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            rules_path = Path(temporary) / "postprocess_rules.json"
            original = {
                "rules": [
                    {
                        "pattern": "短词",
                        "replacement": "短",
                        "regex": False,
                    },
                    {
                        "pattern": "(?<=前)上下文",
                        "replacement": "上下文新",
                        "regex": True,
                    },
                ]
            }
            _write_json(rules_path, original)
            new_rules = [
                {
                    "pattern": "长一些的词",
                    "replacement": "长词",
                    "regex": False,
                },
                {
                    "pattern": "(?<=前)上下文",
                    "replacement": "重复",
                    "regex": True,
                },
                {
                    "pattern": "更长的精确词",
                    "replacement": "精确",
                    "regex": False,
                },
                {
                    "pattern": r"(?<=[\u3400-\u9fff])[ \t]+"
                    r"(?=[\u3400-\u9fff])",
                    "replacement": "",
                    "regex": True,
                },
            ]
            merge_result = merge_postprocess_rules(
                rules_path,
                new_rules,
            )
            self.assertEqual(merge_result["added"], 3)
            self.assertTrue(Path(merge_result["backup"]).is_file())
            self.assertRegex(
                Path(merge_result["backup"]).name,
                r"\.bak\.\d{8}_\d{6}$",
            )
            rules = list(load_postprocess_rules(rules_path))
            self.assertTrue(rules[0].regex)
            self.assertEqual(rules[0].replacement, "")
            self.assertEqual(rules[1].pattern, "(?<=前)上下文")
            self.assertEqual(
                rules[2].pattern,
                "更长的精确词",
            )
            self.assertEqual(rules[3].pattern, "长一些的词")
            self.assertEqual(
                len(
                    [
                        rule
                        for rule in rules
                        if rule.pattern == "(?<=前)上下文"
                    ]
                ),
                1,
            )
            rollback = rollback_last_merge(rules_path)
            self.assertTrue(Path(rollback["restored_from"]).is_file())
            restored = list(load_postprocess_rules(rules_path))
            self.assertEqual(
                [rule.pattern for rule in restored],
                ["短词", "(?<=前)上下文"],
            )

    def test_merge_rejects_invalid_regex_before_backup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            rules_path = Path(temporary) / "postprocess_rules.json"
            _write_json(rules_path, {"rules": []})
            for pattern in (r"(?<=a+)b", r".*坏词"):
                with self.assertRaises(ValueError):
                    merge_postprocess_rules(
                        rules_path,
                        [
                            {
                                "pattern": pattern,
                                "replacement": "c",
                                "regex": True,
                            }
                        ],
                    )
            self.assertEqual(
                list(rules_path.parent.glob("*.bak.*")),
                [],
            )
            self.assertEqual(
                load_postprocess_rules(rules_path),
                (),
            )

    def test_merge_creates_missing_rules_file_without_backup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            rules_path = Path(temporary) / "new" / "rules.json"
            result = merge_postprocess_rules(
                rules_path,
                [
                    {
                        "pattern": "生造词",
                        "replacement": "正确词",
                        "regex": False,
                    }
                ],
            )
            self.assertIsNone(result["backup"])
            self.assertTrue(rules_path.is_file())
            self.assertEqual(
                [rule.pattern for rule in load_postprocess_rules(rules_path)],
                ["生造词"],
            )


class LlmJudgeTests(unittest.TestCase):
    def test_config_example_does_not_contain_a_key(self) -> None:
        data = json.loads(
            (PROJECT_ROOT / "config.example.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(data.get("llm_api_key"), "")

    def test_extract_json_array_accepts_fenced_json(self) -> None:
        value = _extract_json_array(
            "```json\n[{\"id\": \"candidate-1\"}]\n```"
        )
        self.assertEqual(value, [{"id": "candidate-1"}])

    def test_extract_json_object_and_request_schema(self) -> None:
        value = _extract_json_object(
            "```json\n{\"decisions\": []}\n```"
        )
        self.assertEqual(value, {"decisions": []})
        body = _build_request_body(
            [
                {
                    "id": "cand_001",
                    "candidate": "尖沟传媒",
                    "suggested_target": "尖勾传媒",
                    "match_type": "exact",
                    "count": 3,
                    "in_dictionary": False,
                    "samples": [],
                }
            ],
            ["尖勾传媒"],
            "mock-model",
            {
                "type": "json_schema",
                "json_schema": {"name": "test"},
            },
        )
        decoded = json.loads(body)
        self.assertEqual(decoded["temperature"], 0)
        self.assertEqual(
            decoded["response_format"]["type"],
            "json_schema",
        )
        self.assertEqual(
            json.loads(decoded["messages"][1]["content"])[
                "known_targets"
            ],
            ["尖勾传媒"],
        )
        self.assertNotIn("secret", body.decode("utf-8"))

    def test_json_schema_request_falls_back_to_json_object(self) -> None:
        candidates = [
            {
                "id": "cand_001",
                "candidate": "尖沟传媒",
                "suggested_target": "尖勾传媒",
                "match_type": "exact",
                "count": 2,
                "in_dictionary": False,
                "samples": [],
            }
        ]
        with patch(
            "sensevoice_batch.llm_rule_judge._post_content",
            side_effect=[
                _SchemaUnsupportedError("unsupported"),
                '{"decisions": []}',
            ],
        ) as post:
            decisions = _request_batch(
                candidates,
                ["尖勾传媒"],
                "http://localhost/v1",
                "",
                "mock-model",
                45.0,
            )
        self.assertEqual(decisions, [])
        first_body = json.loads(post.call_args_list[0].args[0])
        second_body = json.loads(post.call_args_list[1].args[0])
        self.assertEqual(
            first_body["response_format"]["type"],
            "json_schema",
        )
        self.assertEqual(
            second_body["response_format"]["type"],
            "json_object",
        )

    def test_mock_llm_rejects_single_character_and_bad_regex(self) -> None:
        candidates = [
            {
                "id": "candidate-1",
                "tier": "B",
                "wrong": "皇叔",
                "suggested": "黄叔",
                "contexts": [
                    {
                        "text": "皇叔来了",
                        "file": "sample.srt",
                        "time": "00:00:00,000",
                    }
                ],
            },
            {
                "id": "candidate-2",
                "tier": "B",
                "wrong": "皇",
                "suggested": "黄",
                "contexts": [],
            },
            {
                "id": "candidate-3",
                "tier": "B",
                "wrong": "皇叔",
                "suggested": "黄叔",
                "contexts": [],
            },
            {
                "id": "candidate-4",
                "tier": "B",
                "wrong": "坏词",
                "suggested": "好词",
                "contexts": [],
            },
        ]
        responses = [
            {
                "id": "candidate-1",
                "decision": "approve_exact",
                "pattern": "皇叔",
                "replacement": "黄叔",
                "regex": False,
                "reason": "上下文明确",
            },
            {
                "id": "candidate-2",
                "decision": "approve_exact",
                "pattern": "皇",
                "replacement": "黄",
                "regex": False,
                "reason": "单字",
            },
            {
                "id": "candidate-3",
                "decision": "approve_regex",
                "pattern": r"(?<=a+)b",
                "replacement": "黄叔",
                "regex": True,
                "reason": "非法后顾",
            },
            {
                "id": "candidate-4",
                "decision": "reject",
                "pattern": "",
                "replacement": "",
                "regex": False,
                "reason": "语义不符",
            },
        ]
        with patch(
            "sensevoice_batch.llm_rule_judge._request_batch",
            return_value=responses,
        ):
            result = judge_candidates(
                candidates,
                ["皇叔来了"],
                "http://localhost/v1",
                "",
                "mock-model",
                batch_size=10,
            )
        self.assertEqual(result["requested"], 4)
        self.assertEqual(len(result["approved"]), 1)
        self.assertEqual(len(result["rejected"]), 3)
        approved = result["approved"][0]
        self.assertEqual(approved["rule"]["matches"], 1)
        reasons = {
            item["id"]: item["llm_validation"]
            for item in result["rejected"]
        }
        self.assertIn("单字", reasons["candidate-2"])
        self.assertIn("正则", reasons["candidate-3"])


if __name__ == "__main__":
    unittest.main()
