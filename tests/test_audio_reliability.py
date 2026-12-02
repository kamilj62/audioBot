import os
import unittest
from unittest.mock import patch

import numpy as np
import speech_recognition as sr

from genai_voice.processing.audio import Audio
from app.chatbot_gradio_runner import generate_browser_audio


class AudioReliabilityTests(unittest.TestCase):

    def setUp(self):
        self.audio = Audio.__new__(Audio)
        self.recording = (
            16000,
            np.array([0, 1000, -1000, 500], dtype=np.int16)
        )

    def test_empty_recording(self):
        with patch.object(sr, "Recognizer") as recognizer:
            result = self.audio.transcribe_via_google(
                (16000, np.array([], dtype=np.int16))
            )
            self.assertEqual(result, "")
            recognizer.assert_not_called()

    def test_silent_recording(self):
        with patch.object(sr, "Recognizer") as recognizer:
            result = self.audio.transcribe_via_google(
                (16000, np.zeros(100, dtype=np.int16))
            )
            self.assertEqual(result, "")
            recognizer.assert_not_called()

    def test_invalid_audio(self):
        with patch.object(sr, "Recognizer") as recognizer:
            with self.assertRaises(ValueError):
                self.audio.transcribe_via_google(
                    (16000, np.array([0.0, np.nan]))
                )
            recognizer.assert_not_called()

    def test_google_transcription_success(self):
        with patch.object(sr, "Recognizer") as recognizer:
            client = recognizer.return_value
            client.recognize_google.return_value = (
                "Machine learning is working."
            )

            result = self.audio.transcribe_via_google(
                self.recording
            )

            self.assertEqual(
                result, "Machine learning is working."
            )
            self.assertEqual(client.operation_timeout, 15)

            args, kwargs = (
                client.recognize_google.call_args
            )

            self.assertIsInstance(args[0], sr.AudioData)
            self.assertEqual(args[0].sample_rate, 16000)
            self.assertEqual(args[0].sample_width, 2)
            self.assertTrue(
                kwargs["endpoint"].startswith("https://")
            )

    def test_unrecognized_speech(self):
        with patch.object(sr, "Recognizer") as recognizer:
            recognizer.return_value.recognize_google.side_effect = (
                sr.UnknownValueError()
            )
            self.assertEqual(
                self.audio.transcribe_via_google(
                    self.recording
                ),
                "",
            )

    def test_google_provider_selection(self):
        with patch.dict(
            os.environ, {"STT_PROVIDER": "google"}
        ):
            with patch.object(
                self.audio,
                "transcribe_via_google",
                return_value="Google transcript",
            ) as google:
                result = (
                    self.audio.get_prompt_from_gradio_audio(
                        self.recording, use_api=True
                    )
                )
                self.assertEqual(result, "Google transcript")
                google.assert_called_once()

    def test_openai_provider_selection(self):
        with patch.dict(
            os.environ, {"STT_PROVIDER": "openai"}
        ):
            with patch.object(
                self.audio,
                "transcribe_via_api",
                return_value="OpenAI transcript",
            ) as openai:
                result = (
                    self.audio.get_prompt_from_gradio_audio(
                        self.recording, use_api=True
                    )
                )
                self.assertEqual(result, "OpenAI transcript")
                openai.assert_called_once()

    def test_unsupported_provider(self):
        with patch.dict(
            os.environ, {"STT_PROVIDER": "invalid"}
        ):
            with self.assertRaises(ValueError):
                self.audio.get_prompt_from_gradio_audio(
                    self.recording, use_api=True
                )

    def test_browser_audio_disabled(self):
        with patch(
            "app.chatbot_gradio_runner.gTTS"
        ) as tts:
            self.assertIsNone(
                generate_browser_audio("Hello", False)
            )
            tts.assert_not_called()

    def test_browser_audio_empty_text(self):
        with patch(
            "app.chatbot_gradio_runner.gTTS"
        ) as tts:
            self.assertIsNone(
                generate_browser_audio("  ", True)
            )
            tts.assert_not_called()

    def test_browser_audio_success(self):
        with patch(
            "app.chatbot_gradio_runner.gTTS"
        ) as tts:
            def write_audio(buffer):
                buffer.write(b"mock-mp3-content")

            tts.return_value.write_to_fp.side_effect = (
                write_audio
            )

            self.assertEqual(
                generate_browser_audio("Hello", True),
                b"mock-mp3-content",
            )

    def test_browser_audio_failure(self):
        with patch(
            "app.chatbot_gradio_runner.gTTS",
            side_effect=RuntimeError("Mock failure"),
        ):
            with patch(
                "app.chatbot_gradio_runner.gr.Warning"
            ) as warning:
                self.assertIsNone(
                    generate_browser_audio("Hello", True)
                )
                warning.assert_called_once()


if __name__ == "__main__":
    unittest.main()
