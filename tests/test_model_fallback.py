import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
)

from genai_voice.models.open_ai import CustomOpenAIModel


def status_error(status):
    request = httpx.Request(
        "POST", "https://example.invalid"
    )
    response = httpx.Response(
        status, request=request
    )
    return APIStatusError(
        "Mock provider error",
        response=response,
        body=None,
    )


def chunk(text):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=text)
            )
        ]
    )


def stream(*items):
    def iterator():
        for item in items:
            if isinstance(item, Exception):
                raise item
            yield chunk(item)

    result = MagicMock()
    result.__enter__.return_value = iterator()
    result.__exit__.return_value = False
    return result


class ModelFallbackTests(unittest.TestCase):

    def setUp(self):
        env = patch.dict(
            os.environ,
            {
                "GEMINI_FALLBACK_MODELS":
                    "fallback-one,fallback-two"
            },
        )
        env.start()
        self.addCleanup(env.stop)

        self.model = CustomOpenAIModel.__new__(
            CustomOpenAIModel
        )
        self.model.model_name_and_version = "primary"

        self.model.client = MagicMock()
        self.model.model_config = SimpleNamespace(
            generation={
                "temperature": 0.2,
                "top_p": 1.0,
                "max_output_tokens": 64,
            }
        )

        self.create = (
            self.model.client.chat.completions.create
        )

        self.messages = [
            {"role": "user", "content": "Test question"}
        ]

    def generate(self):
        return self.model.generate_stream(
            self.messages, None
        )

    def called_models(self):
        return [
            call.kwargs["model"]
            for call in self.create.call_args_list
        ]

    def test_primary_success(self):
        self.create.return_value = stream("Hello")
        self.assertEqual(list(self.generate()), ["Hello"])
        self.assertEqual(self.called_models(), ["primary"])

    def test_first_fallback(self):
        self.create.side_effect = [
            status_error(503),
            stream("Recovered"),
        ]
        self.assertEqual(
            list(self.generate()), ["Recovered"]
        )
        self.assertEqual(
            self.called_models(),
            ["primary", "fallback-one"],
        )

    def test_second_fallback(self):
        self.create.side_effect = [
            status_error(503),
            status_error(429),
            stream("Recovered"),
        ]
        self.assertEqual(
            list(self.generate()), ["Recovered"]
        )
        self.assertEqual(
            self.called_models(),
            ["primary", "fallback-one", "fallback-two"],
        )

    def test_maximum_three_attempts(self):
        self.create.side_effect = status_error(503)
        with self.assertRaises(APIStatusError):
            list(self.generate())
        self.assertEqual(self.create.call_count, 3)

    def test_authentication_failure(self):
        self.create.side_effect = status_error(401)
        with self.assertRaises(APIStatusError):
            list(self.generate())
        self.assertEqual(self.create.call_count, 1)

    def test_malformed_request(self):
        self.create.side_effect = status_error(400)
        with self.assertRaises(APIStatusError):
            list(self.generate())
        self.assertEqual(self.create.call_count, 1)

    def test_connection_failure(self):
        request = httpx.Request(
            "POST", "https://example.invalid"
        )
        self.create.side_effect = [
            APIConnectionError(request=request),
            stream("Recovered"),
        ]
        self.assertEqual(
            list(self.generate()), ["Recovered"]
        )
        self.assertEqual(self.create.call_count, 2)

    def test_timeout(self):
        request = httpx.Request(
            "POST", "https://example.invalid"
        )
        self.create.side_effect = [
            APITimeoutError(request=request),
            stream("Recovered"),
        ]
        self.assertEqual(
            list(self.generate()), ["Recovered"]
        )
        self.assertEqual(self.create.call_count, 2)

    def test_partial_stream_never_switches_models(self):
        self.create.return_value = stream(
            "Partial response",
            status_error(503),
        )
        generator = self.generate()
        self.assertEqual(
            next(generator), "Partial response"
        )
        with self.assertRaises(APIStatusError):
            next(generator)
        self.assertEqual(self.create.call_count, 1)

    def test_empty_response(self):
        self.create.return_value = stream()
        with self.assertRaises(RuntimeError):
            list(self.generate())
        self.assertEqual(self.create.call_count, 1)

    def test_model_configuration_and_deduplication(self):
        with patch.dict(
            os.environ,
            {
                "GEMINI_FALLBACK_MODELS":
                    "primary,one,one,two,three"
            },
        ):
            self.assertEqual(
                self.model._candidate_models(),
                ["primary", "one", "two"],
            )

    def test_empty_messages(self):
        with self.assertRaises(ValueError):
            list(self.model.generate_stream([], None))
        self.create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
