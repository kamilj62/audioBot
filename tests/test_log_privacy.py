"""Regression coverage for legacy diagnostics that could expose provider data."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from genai_voice.config.defaults import Config
from genai_voice.models.open_ai import CustomOpenAIModel


class LogPrivacyTests(unittest.TestCase):
    def test_config_representation_omits_credentials(self):
        with patch.object(Config, "OPENAI_API_KEY", "mock-openai-credential"), patch.object(
            Config, "GEMINI_API_KEY", "mock-gemini-credential"
        ):
            display = repr(Config())

        self.assertNotIn("mock-openai-credential", display)
        self.assertNotIn("mock-gemini-credential", display)

    def test_empty_nonstream_response_does_not_expose_provider_payload(self):
        provider = MagicMock()
        provider.chat.completions.create.return_value = SimpleNamespace(
            choices=[], debug="private mock payload"
        )
        with patch("genai_voice.models.open_ai.OpenAI", return_value=provider):
            model = CustomOpenAIModel(api_key="mock")

        with self.assertRaises(ValueError) as error:
            model.generate([{"role": "user", "content": "Synthetic test"}], None)

        self.assertEqual(str(error.exception), "Model returned no response text.")
