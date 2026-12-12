from __future__ import annotations

import unittest

from sensevoice_batch.streaming_media import build_audio_filter


class StreamingFilterTests(unittest.TestCase):
    def test_dynaudnorm_toggle_changes_filter_chain(self) -> None:
        enabled = build_audio_filter(True)
        disabled = build_audio_filter(False)
        self.assertTrue(enabled.endswith(",dynaudnorm"))
        self.assertNotIn("dynaudnorm", disabled)
        self.assertIn("highpass=f=100", disabled)
        self.assertIn("lowpass=f=7500", disabled)


if __name__ == "__main__":
    unittest.main()
