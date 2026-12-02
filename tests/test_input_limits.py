import unittest
from unittest.mock import patch

import numpy as np

from app import chatbot_gradio_runner as runner


class InputLimitTests(unittest.TestCase):

    def test_valid_mono_recording(self):
        self.assertTrue(
            runner.valid_recording(
                (16000, np.ones(16000, dtype=np.int16))
            )
        )

    def test_valid_stereo_recording(self):
        self.assertTrue(
            runner.valid_recording(
                (16000, np.ones((16000, 2), dtype=np.int16))
            )
        )

    def test_missing_recording(self):
        self.assertFalse(runner.valid_recording(None))

    def test_invalid_sample_rate(self):
        samples = np.ones(100, dtype=np.int16)

        for rate in [0, -1, 7999, 192001, "16000"]:
            with self.subTest(rate=rate):
                self.assertFalse(
                    runner.valid_recording((rate, samples))
                )

    def test_empty_recording(self):
        self.assertFalse(
            runner.valid_recording(
                (16000, np.array([], dtype=np.int16))
            )
        )

    def test_invalid_dimensions(self):
        for shape in [(10, 3), (10, 2, 2), (10, 0)]:
            with self.subTest(shape=shape):
                self.assertFalse(
                    runner.valid_recording(
                        (16000, np.ones(shape))
                    )
                )

    def test_nonfinite_samples(self):
        for value in [np.nan, np.inf, -np.inf]:
            with self.subTest(value=value):
                self.assertFalse(
                    runner.valid_recording(
                        (16000, np.array([0.0, value]))
                    )
                )

    def test_recording_duration_limit(self):
        rate = 8000
        limit = rate * runner.MAX_AUDIO_SECONDS

        self.assertTrue(
            runner.valid_recording(
                (rate, np.ones(limit, dtype=np.int16))
            )
        )

        self.assertFalse(
            runner.valid_recording(
                (rate, np.ones(limit + 1, dtype=np.int16))
            )
        )

    def test_recording_sample_limit(self):
        with patch.object(runner, "MAX_AUDIO_SAMPLES", 100):
            self.assertTrue(
                runner.valid_recording(
                    (16000, np.ones(100, dtype=np.int16))
                )
            )

            self.assertFalse(
                runner.valid_recording(
                    (16000, np.ones(101, dtype=np.int16))
                )
            )

    def test_history_pair_limit(self):
        history = [
            [f"Question {i}", f"Answer {i}"]
            for i in range(20)
        ]

        result = runner.bounded_history(history)

        self.assertEqual(
            len(result), runner.MAX_HISTORY_PAIRS
        )

        self.assertEqual(
            result, history[-runner.MAX_HISTORY_PAIRS:]
        )

    def test_history_character_limit(self):
        history = [
            ["x" * 2000, "y" * 2000]
            for _ in range(10)
        ]

        result = runner.bounded_history(history)

        total = sum(
            len(item)
            for pair in result
            for item in pair
        )

        self.assertLessEqual(
            total, runner.MAX_HISTORY_CHARS
        )

        self.assertEqual(result, history[-6:])

    def test_unsupported_persona(self):
        with patch.object(runner, "ChatBot") as chatbot:
            with self.assertRaises(ValueError):
                runner.get_bot("Unsupported persona")

            chatbot.assert_not_called()


if __name__ == "__main__":
    unittest.main()
