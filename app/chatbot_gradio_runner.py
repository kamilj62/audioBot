"""Script to run the gradio as code"""

import gradio as gr
import os
from io import BytesIO
import numpy as np
from gtts import gTTS
from app.rate_limit import RateLimiter
from genai_voice.bots.chatbot import ChatBot
from genai_voice.logger.log_utils import log, LogLevels
from genai_voice.defintions.prompts import (
    TRAVEL_AGENT_PROMPT,
    FINANCIAL_PROMPT,
    CALL_CENTER_PROMPT_WITH_INTENTS_CATEGORIES,
    INTERVIEW_COACH_PROMPT
)

# Mapping of UI Role Names to their actual Prompt constants
ROLE_MAPPING = {
    "Travel Agent": TRAVEL_AGENT_PROMPT,
    "Financial Assistant": FINANCIAL_PROMPT,
    "Smart Call Center": CALL_CENTER_PROMPT_WITH_INTENTS_CATEGORIES,
    "Tech Interview Coach": INTERVIEW_COACH_PROMPT
}

# Public demo resource limits
MAX_MESSAGE_CHARS = 4000
MAX_AUDIO_SECONDS = 60
MAX_AUDIO_SAMPLES = 6000000
MAX_HISTORY_PAIRS = 10
MAX_HISTORY_CHARS = 24000

REQUEST_LIMITER = RateLimiter(
    per_minute=int(os.getenv("REQUESTS_PER_MINUTE", "10")),
    per_day=int(os.getenv("REQUESTS_PER_DAY", "200")),
)

RATE_LIMIT_MESSAGE = (
    "The public demo has reached its request limit. "
    "Please try again later."
)


def valid_recording(audio):
    """Validate recording dimensions before transcription."""
    if not isinstance(audio, (tuple, list)) or len(audio) != 2:
        return False

    rate, samples = audio

    if not isinstance(rate, (int, np.integer)):
        return False

    if not 8000 <= rate <= 192000:
        return False

    if not isinstance(samples, np.ndarray):
        return False

    if samples.ndim not in (1, 2):
        return False

    if samples.ndim == 2 and not 1 <= samples.shape[1] <= 2:
        return False

    return (
        0 < samples.size <= MAX_AUDIO_SAMPLES
        and samples.shape[0] <= rate * MAX_AUDIO_SECONDS
        and samples.dtype.kind in "iuf"
        and np.isfinite(samples).all()
    )


def bounded_history(history):
    """Limit previous conversation context sent to Gemini."""
    selected = []
    remaining = MAX_HISTORY_CHARS

    for pair in reversed(history[-MAX_HISTORY_PAIRS:]):
        if not all(isinstance(item, str) for item in pair):
            continue

        size = sum(len(item) for item in pair)

        if size > remaining:
            break

        selected.append(pair)
        remaining -= size

    return list(reversed(selected))


# Global cache for bot instances
BOT_INSTANCES = {}

def get_bot(role_name):
    """Lazily initialize and return a bot instance for a specific role"""
    if role_name not in ROLE_MAPPING:
        raise ValueError("Unsupported persona")

    if role_name not in BOT_INSTANCES:
        prompt = ROLE_MAPPING.get(role_name, TRAVEL_AGENT_PROMPT)
        log(f"Initializing new bot instance for: {role_name}", log_level=LogLevels.ON)
        BOT_INSTANCES[role_name] = ChatBot(prompt=prompt, enable_speakers=False, threaded=True)
    return BOT_INSTANCES[role_name]

# Premium CSS for better readability
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

body {
    font-family: 'Inter', sans-serif !important;
}

.gradio-container {
    max-width: 1000px !important;
    margin: 0 auto !important;
}

/* Chat bubble styling */
.chatbot .message.user {
    background-color: var(--primary-600) !important;
    border-radius: 12px 12px 4px 12px !important;
}

.chatbot .message.assistant {
    background-color: var(--background-fill-secondary) !important;
    border-radius: 12px 12px 12px 4px !important;
}

.chatbot .message {
    font-size: 16px !important;
    line-height: 1.6 !important;
    padding: 12px 16px !important;
    margin-bottom: 8px !important;
}

h1 {
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
    margin-bottom: 24px !important;
}

"""

def generate_browser_audio(text, enabled):
    """Generate MP3 bytes for browser playback."""
    if not enabled or not text.strip():
        return None

    try:
        buffer = BytesIO()
        gTTS(text=text, lang="en", timeout=15).write_to_fp(buffer)
        return buffer.getvalue()
    except Exception as exc:
        log(
            f"Browser audio generation failed: {type(exc).__name__}",
            log_level=LogLevels.ON
        )
        gr.Warning("Audio unavailable. Text response is still available.")
        return None


def run():
    """Run the Gradio browser app."""
    use_local_whisper = os.getenv("USE_LOCAL_WHISPER", "false").strip().lower() == "true"
    stt_provider = os.getenv("STT_PROVIDER", "google").strip().lower()
    if use_local_whisper:
        transcription_notice = "Microphone recordings are processed on the AudioBot server."
    elif stt_provider == "google":
        transcription_notice = "Microphone recordings are sent to Google for transcription."
    elif stt_provider == "openai":
        transcription_notice = "Microphone recordings are sent to OpenAI for transcription."
    else:
        transcription_notice = "Microphone transcription is unavailable."

    def transcribe_and_auto_submit(audio, role_name, history, voice_enabled):
        """Transcribe and immediately trigger the response generator"""
        if not audio:
            yield history, "", None
            return
        
        if not valid_recording(audio):
            gr.Warning(
                "Invalid recording or recording exceeds the audio limit. "
                "Please record up to 60 seconds."
            )
            yield history, "", None
            return

        if not REQUEST_LIMITER.allow():
            gr.Warning(RATE_LIMIT_MESSAGE)
            yield history, "", None
            return

        try:
            bot = get_bot(role_name)
            text_input = bot.audio.get_prompt_from_gradio_audio(
                audio, use_api=not use_local_whisper
            )
        except Exception as exc:
            log(
                f"Transcription failed: {type(exc).__name__}",
                log_level=LogLevels.ON
            )
            gr.Warning(
                "Speech recognition is temporarily unavailable. "
                "Please try again or type your message."
            )
            yield history, "", None
            return
        
        if not text_input or not text_input.strip():
            log("No speech detected in audio.", log_level=LogLevels.ON)
            yield history, "", None
            return
            
        if len(text_input) > MAX_MESSAGE_CHARS:
            gr.Warning("Transcription exceeds the message limit.")
            yield history, "", None
            return

        log("Microphone transcription completed.", log_level=LogLevels.ON)
        
        # In Gradio 6, content MUST be a list of blocks
        history.append({
            "role": "user", 
            "content": [{"type": "text", "text": text_input}]
        })
        yield history, "", None
        
        # Bot placeholder
        history.append({
            "role": "assistant", 
            "content": [{"type": "text", "text": ""}]
        })
        
        # Convert history for LLM (pull text out of nested blocks)
        llm_history = []
        # Go through valid message pairs in history (User, Assistant)
        # We skip the last message (placeholder) and the current user message (just added)
        for i in range(0, len(history)-2, 2):
            try:
                user_msg = history[i]['content'][0]['text']
                bot_msg = history[i+1]['content'][0]['text']
                llm_history.append([user_msg, bot_msg])
            except (KeyError, IndexError):
                continue
        
        # Stream from bot
        try:
            for chunk in bot.respond_stream(
                text_input, bounded_history(llm_history), enable_voice=False
            ):
                history[-1]["content"][0]["text"] += chunk
                yield history, "", None

        except Exception as exc:
            log(
                f"Response generation failed: {type(exc).__name__}",
                log_level=LogLevels.ON
            )

            partial = history[-1]["content"][0]["text"]

            if partial.strip():
                history[-1]["content"][0]["text"] += (
                    "\n\n[Response interrupted. Please try again.]"
                )
            else:
                history.pop()
                history.pop()

            gr.Warning(
                "AI service temporarily unavailable. "
                "Please try again shortly."
            )

            yield history, text_input, None
            return

        if voice_enabled:
            speech = generate_browser_audio(
                history[-1]["content"][0]["text"],
                voice_enabled
            )
            yield history, "", speech

    def get_response_stream(text_input, history, role_name, voice_enabled):
        """Streaming response triggered by manual submit"""
        if not text_input or not text_input.strip():
            yield history, "", None
            return
            
        if len(text_input) > MAX_MESSAGE_CHARS:
            gr.Warning("Messages are limited to 4,000 characters.")
            yield history, text_input, None
            return

        if not REQUEST_LIMITER.allow():
            gr.Warning(RATE_LIMIT_MESSAGE)
            yield history, text_input, None
            return

        # Gradio 6 Block Format
        history.append({
            "role": "user", 
            "content": [{"type": "text", "text": text_input}]
        })
        yield history, "", None
        
        history.append({
            "role": "assistant", 
            "content": [{"type": "text", "text": ""}]
        })
        
        llm_history = []
        for i in range(0, len(history)-2, 2):
            try:
                user_msg = history[i]['content'][0]['text']
                bot_msg = history[i+1]['content'][0]['text']
                llm_history.append([user_msg, bot_msg])
            except (KeyError, IndexError):
                continue
        
        try:
            bot = get_bot(role_name)
            for chunk in bot.respond_stream(
                text_input, bounded_history(llm_history), enable_voice=False
            ):
                history[-1]["content"][0]["text"] += chunk
                yield history, "", None

        except Exception as exc:
            log(
                f"Response generation failed: {type(exc).__name__}",
                log_level=LogLevels.ON
            )

            partial = history[-1]["content"][0]["text"]

            if partial.strip():
                history[-1]["content"][0]["text"] += (
                    "\n\n[Response interrupted. Please try again.]"
                )
            else:
                history.pop()
                history.pop()

            gr.Warning(
                "AI service temporarily unavailable. "
                "Please try again shortly."
            )

            yield history, text_input, None
            return

        if voice_enabled:
            speech = generate_browser_audio(
                history[-1]["content"][0]["text"],
                voice_enabled
            )
            yield history, "", speech

    def change_role(new_role):
        return [], "", None

    # Gradio 6
    with gr.Blocks(
        title="Audio-Bot: Tech Interview Coach",
        analytics_enabled=False,
        delete_cache=(600, 3600),
    ) as demo:
        gr.Markdown("# 🕹️ Interactive AI Assistant")
        
        with gr.Row():
            with gr.Column(scale=2):
                role_dropdown = gr.Dropdown(
                    choices=list(ROLE_MAPPING.keys()),
                    value="Tech Interview Coach",
                    label="Persona",
                    interactive=True
                )
            with gr.Column(scale=1):
                voice_toggle = gr.Checkbox(value=False, label="Speak Aloud")
            with gr.Column(scale=1):
                clear_btn = gr.Button("🗑️ Reset", variant="secondary")

        chat_ui = gr.Chatbot(label="Conversation", height=500, show_label=False)

        audio_output = gr.Audio(
            label="Assistant Voice",
            format="mp3",
            autoplay=True,
            interactive=False
        )
        
        with gr.Row():
            audio_input = gr.Audio(
                sources=["microphone"], 
                type="numpy", 
                label="Talk",
                interactive=True
            )
            
            with gr.Column(scale=4):
                text_input = gr.Textbox(
                    label="Message", 
                    placeholder="Transcription appears here...", 
                    lines=2,
                    autofocus=True
                )
        
        gr.Markdown(
            f"Privacy: {transcription_notice} "
            "Messages are processed by Gemini. "
            "Optional voice responses use Google text-to-speech. "
            "Please avoid sharing sensitive personal information."
        )

        submit_btn = gr.Button("Send", variant="primary")
        
        role_dropdown.change(fn=change_role, inputs=[role_dropdown], outputs=[chat_ui, text_input, audio_output])
        clear_btn.click(fn=lambda: ([], "", None), outputs=[chat_ui, text_input, audio_output])

        audio_input.stop_recording(
            fn=transcribe_and_auto_submit,
            inputs=[audio_input, role_dropdown, chat_ui, voice_toggle],
            outputs=[chat_ui, text_input, audio_output],
            concurrency_id="ai_requests",
            concurrency_limit=1,
        )
        
        submit_btn.click(
            fn=get_response_stream, 
            inputs=[text_input, chat_ui, role_dropdown, voice_toggle], 
            outputs=[chat_ui, text_input, audio_output],
            concurrency_id="ai_requests",
            concurrency_limit=1,
        )
        
        text_input.submit(
            fn=get_response_stream, 
            inputs=[text_input, chat_ui, role_dropdown, voice_toggle], 
            outputs=[chat_ui, text_input, audio_output],
            concurrency_id="ai_requests",
            concurrency_limit=1,
        )

    # Bound pending requests and disable direct queue bypass.
    demo.queue(
        max_size=10,
        api_open=False,
        default_concurrency_limit=1,
    )

    # Configure for server deployment (0.0.0.0)
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        max_file_size="20mb",
        max_threads=8,
        state_session_capacity=100,
        enable_monitoring=False,
        strict_cors=True,
        show_error=False,
        share=False, 
        theme=gr.themes.Soft(),
        css=CSS
    )

# poetry run RunChatBotScript
def run_with_file_support():
    chatbot = ChatBot(enable_speakers=True, threaded=True)
    history = []
    def get_response_from_file(file):
        prompt = chatbot.get_prompt_from_file(file)
        response = chatbot.respond(prompt, history)
        history.append([prompt, response])
        return response
    gr.Interface(get_response_from_file, gr.Audio(sources="microphone", type="filepath"), "text").launch()

if __name__ == "__main__":
    run()
