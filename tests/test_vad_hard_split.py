from __future__ import annotations

import unittest

import numpy as np

from sensevoice_batch.vad_segmenter import (
    SAMPLE_RATE,
    SpeechSegment,
    split_speech_segment,
)


class HardSplitTests(unittest.TestCase):
    def test_32_second_segment_is_split_and_timestamps_are_contiguous(
        self,
    ) -> None:
        duration = 32.2
        sample_count = int(round(duration * SAMPLE_RATE))
        positions = np.arange(sample_count, dtype=np.float32)
        samples = (
            np.sin(2.0 * np.pi * 220.0 * positions / SAMPLE_RATE)
            * np.float32(0.2)
        )
        dip_start = int(round(13.0 * SAMPLE_RATE))
        dip_end = int(round(13.2 * SAMPLE_RATE))
        samples[dip_start:dip_end] = 0.0

        source = SpeechSegment(
            samples=samples,
            start=100.0,
            end=100.0 + duration,
        )
        chunks = split_speech_segment(
            source,
            hard_max_speech_duration=15.0,
        )

        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0].start, source.start)
        self.assertAlmostEqual(chunks[-1].end, source.end, places=6)
        for left, right in zip(chunks, chunks[1:]):
            self.assertEqual(left.end, right.start)
        for chunk in chunks:
            self.assertLessEqual(chunk.end - chunk.start, 15.0)
        self.assertAlmostEqual(
            chunks[0].end - chunks[0].start,
            13.0,
            places=2,
        )

    def test_disabled_hard_limit_returns_original_segment(self) -> None:
        source = SpeechSegment(
            samples=np.zeros(SAMPLE_RATE * 31, dtype=np.float32),
            start=7.0,
            end=38.0,
        )
        self.assertEqual(
            split_speech_segment(
                source,
                hard_max_speech_duration=None,
            ),
            [source],
        )
        self.assertEqual(
            split_speech_segment(
                source,
                hard_max_speech_duration=0,
            ),
            [source],
        )


if __name__ == "__main__":
    unittest.main()
