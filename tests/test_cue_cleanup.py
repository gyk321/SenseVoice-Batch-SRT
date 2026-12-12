from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sensevoice_batch.sensevoice_backend import DecodedSpeech
from sensevoice_batch.srt_output import AtomicSrtWriter
from sensevoice_batch.worker_pipeline import iter_decoded_cues


class CueCleanupTests(unittest.TestCase):
    def test_punctuation_only_cue_merges_into_previous_cue(self) -> None:
        decoded = DecodedSpeech(
            start=10.0,
            end=11.0,
            text="你好。，再见！",
            tokens=["你", "好", "。", "，", "再", "见", "！"],
            token_timestamps=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        )
        cues = list(iter_decoded_cues(decoded))

        self.assertEqual([cue[2] for cue in cues], ["你好。，", "再见！"])
        self.assertGreater(cues[0][1], 10.2)

    def test_punctuation_at_segment_start_is_dropped(self) -> None:
        decoded = DecodedSpeech(
            start=20.0,
            end=21.0,
            text="。你好",
            tokens=["。", "你", "好"],
            token_timestamps=[0.0, 0.2, 0.4],
        )
        self.assertEqual(
            list(iter_decoded_cues(decoded)),
            [(20.2, 20.9, "你好")],
        )

    def test_srt_writer_rejects_punctuation_only_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "sample.wav"
            writer = AtomicSrtWriter(target)
            with writer:
                self.assertFalse(writer.add_cue(0.0, 0.1, "。？"))
                self.assertTrue(writer.add_cue(0.1, 0.2, "有效文字"))
                writer.commit()
            output = target.with_suffix(".srt").read_text(encoding="utf-8")
            self.assertNotIn("。？", output)
            self.assertIn("有效文字", output)


if __name__ == "__main__":
    unittest.main()
