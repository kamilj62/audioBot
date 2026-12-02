import unittest
from copy import deepcopy
from unittest.mock import MagicMock, patch

import numpy as np

from app import chatbot_gradio_runner as runner


def message(role, text):
    return {
        "role": role,
        "content": [{"type": "text", "text": text}],
    }


def collect(generator):
    return [deepcopy(item) for item in generator]


def interrupted_stream():
    yield "Partial answer"
    raise RuntimeError("Mock interruption")


class GradioHandlerTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with patch.object(
            runner.gr.Blocks, "launch", autospec=True
        ) as launch:
            runner.run()

        cls.demo = launch.call_args.args[0]

        cls.handlers = {
            block_fn.fn.__name__: block_fn.fn
            for block_fn in cls.demo.fns.values()
            if block_fn.fn is not None
        }

    def setUp(self):
        limiter_patch = patch.object(
            runner, "REQUEST_LIMITER"
        )
        self.limiter = limiter_patch.start()
        self.limiter.allow.return_value = True
        self.addCleanup(limiter_patch.stop)

        self.bot = MagicMock()

        self.bot.respond_stream.return_value = iter(
            ["Hello", " world"]
        )

        self.bot.audio.get_prompt_from_gradio_audio.return_value = (
            "Microphone question"
        )

        bot_patch = patch.object(
            runner, "get_bot", return_value=self.bot
        )
        self.get_bot = bot_patch.start()
        self.addCleanup(bot_patch.stop)

        warning_patch = patch.object(
            runner.gr, "Warning"
        )
        self.warning = warning_patch.start()
        self.addCleanup(warning_patch.stop)

        audio_patch = patch.object(
            runner,
            "generate_browser_audio",
            return_value=b"mock-mp3",
        )
        self.browser_audio = audio_patch.start()
        self.addCleanup(audio_patch.stop)

        self.role = "Tech Interview Coach"

        self.recording = (
            16000,
            np.array([0, 1000, -1000], dtype=np.int16),
        )

    def submit(self, text="Test question", history=None, voice=False):
        if history is None:
            history = []

        return collect(
            self.handlers["get_response_stream"](
                text, history, self.role, voice
            )
        )

    def microphone(self, audio, history=None, voice=False):
        if history is None:
            history = []

        return collect(
            self.handlers["transcribe_and_auto_submit"](
                audio, self.role, history, voice
            )
        )

    def test_normal_text_submission(self):
        history, draft, audio = self.submit()[-1]

        self.assertEqual(
            history,
            [
                message("user", "Test question"),
                message("assistant", "Hello world"),
            ],
        )
        self.assertEqual(draft, "")
        self.assertIsNone(audio)

        self.bot.respond_stream.assert_called_once_with(
            "Test question", [], enable_voice=False
        )

    def test_empty_text_submission(self):
        self.assertEqual(
            self.submit("   ")[-1],
            ([], "", None),
        )
        self.get_bot.assert_not_called()

    def test_complete_generation_failure(self):
        self.bot.respond_stream.side_effect = (
            RuntimeError("Mock provider failure")
        )

        self.assertEqual(
            self.submit()[-1],
            ([], "Test question", None),
        )

        self.warning.assert_called_once()
        self.browser_audio.assert_not_called()

    def test_partial_generation_failure(self):
        self.bot.respond_stream.return_value = (
            interrupted_stream()
        )

        history, draft, audio = self.submit()[-1]

        self.assertEqual(len(history), 2)

        answer = history[-1]["content"][0]["text"]

        self.assertIn("Partial answer", answer)
        self.assertIn("Response interrupted", answer)
        self.assertEqual(draft, "Test question")
        self.assertIsNone(audio)

        self.warning.assert_called_once()
        self.browser_audio.assert_not_called()

    def test_text_bot_initialization_failure(self):
        self.get_bot.side_effect = (
            RuntimeError("Mock initialization failure")
        )

        self.assertEqual(
            self.submit()[-1],
            ([], "Test question", None),
        )

        self.warning.assert_called_once()

    def test_successful_microphone_submission(self):
        history, draft, audio = self.microphone(
            self.recording
        )[-1]

        self.assertEqual(
            history,
            [
                message("user", "Microphone question"),
                message("assistant", "Hello world"),
            ],
        )

        self.assertEqual(draft, "")
        self.assertIsNone(audio)

        self.bot.respond_stream.assert_called_once_with(
            "Microphone question", [], enable_voice=False
        )

    def test_transcription_failure(self):
        self.bot.audio.get_prompt_from_gradio_audio.side_effect = (
            RuntimeError("Mock transcription failure")
        )

        self.assertEqual(
            self.microphone(self.recording)[-1],
            ([], "", None),
        )

        self.warning.assert_called_once()
        self.bot.respond_stream.assert_not_called()

    def test_microphone_bot_initialization_failure(self):
        self.get_bot.side_effect = (
            RuntimeError("Mock initialization failure")
        )

        self.assertEqual(
            self.microphone(self.recording)[-1],
            ([], "", None),
        )

        self.warning.assert_called_once()

    def test_missing_recording(self):
        self.assertEqual(
            self.microphone(None)[-1],
            ([], "", None),
        )
        self.get_bot.assert_not_called()

    def test_no_recognized_speech(self):
        self.bot.audio.get_prompt_from_gradio_audio.return_value = ""

        self.assertEqual(
            self.microphone(self.recording)[-1],
            ([], "", None),
        )

        self.bot.respond_stream.assert_not_called()

    def test_voice_disabled(self):
        self.submit(voice=False)
        self.browser_audio.assert_not_called()

    def test_voice_enabled(self):
        history, draft, audio = self.submit(
            voice=True
        )[-1]

        self.assertEqual(audio, b"mock-mp3")

        self.browser_audio.assert_called_once_with(
            "Hello world", True
        )

    def test_conversation_history_forwarding(self):
        previous = [
            message("user", "Previous question"),
            message("assistant", "Previous answer"),
        ]

        self.submit(history=previous)

        self.bot.respond_stream.assert_called_once_with(
            "Test question",
            [["Previous question", "Previous answer"]],
            enable_voice=False,
        )

    def test_independent_conversations(self):
        first_history = [
            message("user", "Session A question"),
            message("assistant", "Session A answer"),
        ]

        self.submit(
            text="Session A follow-up",
            history=first_history,
        )

        self.bot.respond_stream.reset_mock()
        self.bot.respond_stream.return_value = iter(
            ["Session B answer"]
        )

        history, _, _ = self.submit(
            text="Session B question",
            history=[],
        )[-1]

        self.bot.respond_stream.assert_called_once_with(
            "Session B question",
            [],
            enable_voice=False,
        )

        self.assertNotIn("Session A", str(history))

    def test_oversized_text_rejected(self):
        oversized = "x" * (runner.MAX_MESSAGE_CHARS + 1)

        self.assertEqual(
            self.submit(oversized)[-1],
            ([], oversized, None),
        )

        self.get_bot.assert_not_called()
        self.bot.respond_stream.assert_not_called()
        self.warning.assert_called_once()

    def test_oversized_transcription_rejected(self):
        self.bot.audio.get_prompt_from_gradio_audio.return_value = (
            "x" * (runner.MAX_MESSAGE_CHARS + 1)
        )

        self.assertEqual(
            self.microphone(self.recording)[-1],
            ([], "", None),
        )

        self.bot.respond_stream.assert_not_called()
        self.warning.assert_called_once()

    def test_oversized_recording_rejected(self):
        rate = 8000

        recording = (
            rate,
            np.ones(
                rate * runner.MAX_AUDIO_SECONDS + 1,
                dtype=np.int16,
            ),
        )

        self.assertEqual(
            self.microphone(recording)[-1],
            ([], "", None),
        )

        self.get_bot.assert_not_called()
        self.warning.assert_called_once()

    def test_invalid_recording_rejected(self):
        recording = (
            16000,
            np.array([0.0, np.nan]),
        )

        self.assertEqual(
            self.microphone(recording)[-1],
            ([], "", None),
        )

        self.get_bot.assert_not_called()
        self.warning.assert_called_once()

    def test_message_at_limit_accepted(self):
        text = "x" * runner.MAX_MESSAGE_CHARS

        self.submit(text)

        self.bot.respond_stream.assert_called_once_with(
            text, [], enable_voice=False
        )

    def test_long_conversation_context_bounded(self):
        history = []

        for i in range(20):
            history.extend([
                message("user", f"Question {i}"),
                message("assistant", f"Answer {i}"),
            ])

        self.submit(history=history)

        expected = [
            [f"Question {i}", f"Answer {i}"]
            for i in range(10, 20)
        ]

        self.bot.respond_stream.assert_called_once_with(
            "Test question",
            expected,
            enable_voice=False,
        )

    def test_rate_limited_text_submission(self):
        self.limiter.allow.return_value = False

        self.assertEqual(
            self.submit()[-1],
            ([], "Test question", None),
        )

        self.get_bot.assert_not_called()
        self.bot.respond_stream.assert_not_called()
        self.warning.assert_called_once_with(
            runner.RATE_LIMIT_MESSAGE
        )

    def test_rate_limited_microphone_submission(self):
        self.limiter.allow.return_value = False

        self.assertEqual(
            self.microphone(self.recording)[-1],
            ([], "", None),
        )

        self.get_bot.assert_not_called()
        self.bot.audio.get_prompt_from_gradio_audio.assert_not_called()
        self.warning.assert_called_once_with(
            runner.RATE_LIMIT_MESSAGE
        )

    def test_valid_text_consumes_one_reservation(self):
        self.submit()
        self.limiter.allow.assert_called_once()

    def test_valid_microphone_consumes_one_reservation(self):
        self.microphone(self.recording)
        self.limiter.allow.assert_called_once()

    def test_invalid_text_does_not_consume_quota(self):
        self.submit("x" * (runner.MAX_MESSAGE_CHARS + 1))
        self.limiter.allow.assert_not_called()

    def test_invalid_recording_does_not_consume_quota(self):
        self.microphone((16000, np.array([np.nan])))
        self.limiter.allow.assert_not_called()

    def test_role_change_clears_conversation(self):
        result = self.handlers["change_role"](
            "Travel Agent"
        )
        self.assertEqual(result, ([], "", None))


if __name__ == "__main__":
    unittest.main()
