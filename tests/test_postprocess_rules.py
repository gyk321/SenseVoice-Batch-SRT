from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sensevoice_batch.postprocess import (
    apply_postprocess_rules,
    load_postprocess_rules,
)


class PostprocessRuleTests(unittest.TestCase):
    def test_exact_and_regex_rules_apply_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rules.json"
            path.write_text(
                json.dumps(
                    {
                        "rules": [
                            {
                                "pattern": "皇叔",
                                "replacement": "黄叔",
                                "regex": False,
                            },
                            {
                                "pattern": r"黄叔(?=\d)",
                                "replacement": "黄叔老师",
                                "regex": True,
                            },
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            rules = load_postprocess_rules(path)
            self.assertEqual(
                apply_postprocess_rules("皇叔1和皇叔", rules),
                "黄叔老师1和黄叔",
            )

    def test_empty_path_disables_postprocessing(self) -> None:
        self.assertEqual(load_postprocess_rules(None), ())
        self.assertEqual(load_postprocess_rules(""), ())


if __name__ == "__main__":
    unittest.main()
