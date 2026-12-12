from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sensevoice_batch.batch_config import (
    default_batch_config,
    load_batch_config,
)


class BatchConfigTests(unittest.TestCase):
    def test_defaults_match_safe_baseline(self) -> None:
        config = default_batch_config(Path.cwd())
        self.assertEqual(config.language, "zh")
        self.assertFalse(config.dynaudnorm)
        self.assertEqual(config.hard_max_speech_duration, 15.0)
        self.assertIsNone(config.postprocess_rules_path)

    def test_defaults_and_language_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "batch_config.json"
            path.write_text(
                json.dumps(
                    {
                        "language": "中文",
                        "hard_max_speech_duration": 0,
                        "postprocess_rules_path": "rules.json",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            config = load_batch_config(root, path)
            self.assertEqual(config.language, "zh")
            self.assertFalse(config.dynaudnorm)
            self.assertIsNone(config.hard_max_speech_duration)
            self.assertEqual(
                config.postprocess_rules_path,
                (root / "rules.json").resolve(),
            )


if __name__ == "__main__":
    unittest.main()
