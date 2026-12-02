# AudioBot — GenAI Voice Chatbot

A voice-enabled chatbot built with Python, Gemini, and Gradio. Supports travel, financial education, call center, and interview coaching personas. The browser records microphone input, displays streamed text, and can play spoken responses. The demo runs on AWS EC2 in Docker behind Cloudflare Tunnel.

> **My Contributions:** Built on an open-source GenAI voice framework. I extended it with an interview coach persona and handled end-to-end deployment to AWS EC2 using Docker — including server setup, swap configuration, containerization, and making the app publicly accessible.

---

## What It Does

- 🎙️ **Speaks and listens** — uses your microphone for input and plays responses through your speakers
- 🤖 **Multiple bot personas** — switch between travel, financial, call center, and interview coach bots via context files
- 🌐 **Web UI** — interactive Gradio interface accessible in the browser
- ☁️ **Cloud deployed** — runs on AWS EC2 via Docker behind Cloudflare Tunnel
- 🔊 **Flexible audio** — Google speech recognition is the browser default. OpenAI Whisper and local Whisper are optional. Browser playback uses gTTS when enabled.

---

## Demo

🌐 **Live Demo:** [https://audiobot.getformcheck.com/](https://audiobot.getformcheck.com/)

![AudioBot UI](assets/image.png)

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| LLM | Gemini through its OpenAI-compatible API |
| Speech-to-Text | Google via SpeechRecognition by default, with OpenAI or local Whisper as alternatives |
| Text-to-Speech | gTTS for optional browser playback |
| Audio Processing | PyDub, ffmpeg, PyAudio |
| Web UI | Gradio |
| Dependency Management | Poetry |
| Containerization | Docker + Docker Compose |
| Cloud Deployment | AWS EC2 and Cloudflare Tunnel |

---

## Bot Personas

Each persona is powered by a dedicated context file in the `data/` directory:

| Bot | Context File | Description |
|---|---|---|
| Travel Agent | `travel_bot_context.txt` | Answers travel and itinerary questions |
| Financial Advisor | `financial_bot_context.txt` | Answers financial questions |
| Call Center Rep | `call_center_prompt_with_intents_categories_context.txt` | Handles customer service queries with intent classification |
| Interview Coach | `interview_coach_context.txt` | Helps candidates prep for job interviews |

---

## Project Structure

```
audioBot/
├── app/
│   ├── chatbot_gradio_runner.py      # Main Gradio app entry point
│   └── chatbot_gradio_runner.ipynb   # Jupyter notebook version
├── genai_voice/
│   ├── bots/
│   │   └── chatbot.py                # Core ChatBot class (speak, listen, respond)
│   ├── config/
│   │   └── defaults.py               # API keys, model config
│   ├── data_utils/
│   │   └── extract_web_data.py       # Web scraping utilities for context data
│   ├── defintions/
│   │   ├── prompts.py                # System prompts for each bot persona
│   │   └── model_response_formats.py
│   ├── logger/
│   │   └── log_utils.py              # Custom logging utility
│   ├── models/
│   │   ├── open_ai.py                # Gemini chat through the OpenAI-compatible client
│   │   └── claude_sonnet.py          # Claude model config
│   ├── moderation/
│   │   └── responses.py              # Response filtering
│   └── processing/
│       └── audio.py                  # Audio I/O: mic input, STT, TTS, playback
├── data/                             # Context files for each bot persona
├── playground/                       # Streamlit experiments and audio tests
├── Dockerfile
├── docker-compose.yml
├── aws_deployment_guide.md
└── pyproject.toml
```

---

## Getting Started

### Prerequisites

- Python 3.10 or 3.12
- [Poetry](https://python-poetry.org/docs/#installing-with-the-official-installer)
- [ffmpeg](https://www.ffmpeg.org/download.html)
- A [Gemini API key](https://ai.google.dev/gemini-api/docs/api-key) for chat. An OpenAI API key is only needed for OpenAI transcription.

### 1. Clone the repo

```bash
git clone https://github.com/kamilj62/audioBot.git
cd audioBot
```

### 2. Install ffmpeg

**Mac:**
```bash
brew install ffmpeg
```

**Linux:**
```bash
apt install ffmpeg libportaudio2 portaudio19-dev
```

**Windows:** ffmpeg binaries are included in the `libs/` directory.

### 3. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

poetry lock
poetry install
playwright install
```

### 4. Configure environment variables

Create a `.env` file in the root:

```env
GEMINI_API_KEY=your_gemini_key_here
STT_PROVIDER=google
USE_LOCAL_WHISPER=False
```

Use `GEMINI_MODEL_NAME` and `GEMINI_FALLBACK_MODELS` to override the primary model and comma-separated fallbacks. Set `STT_PROVIDER=openai` and supply `OPENAI_API_KEY` to use OpenAI Whisper. Local Whisper requires the optional model dependencies and sufficient memory.

### 5. Run the app

**Option A — Jupyter Notebook:**
```bash
ipython kernel install --user --name=venv
jupyter notebook app/chatbot_gradio_runner.ipynb
```

**Option B — Python script:**
```bash
poetry run RunChatBotScript
```

---

## Public demo limits and verification

The public application runs on Python 3.10 and Gradio 6.12.0. The Docker build installs the application dependencies from `requirements-production.txt` and runs `pip check`. Poetry installs the broader local development and notebook dependencies.

The web app accepts messages up to 4,000 characters and microphone uploads up to 20 MB, 60 seconds, and 6,000,000 samples. Prior model context is limited to 10 turns and 24,000 characters. The queue accepts up to 10 pending requests and runs one AI callback at a time. The process-wide sliding request limits default to 10 per minute and 200 per 24 hours. Configure them with `REQUESTS_PER_MINUTE` and `REQUESTS_PER_DAY`. Their counters reset when the process restarts.

Microphone input is sent to the configured transcription provider unless local Whisper is enabled. Gemini processes chat messages, and enabled browser playback sends answer text to Google text-to-speech. Gradio's periodic cache cleanup removes files older than one hour when it runs. Use synthetic data for testing and avoid sensitive content in the public demo.

Run the permanent regression suite without provider keys or API calls:

```sh
python -m unittest discover -s tests -v
```

## AWS Deployment

This app is deployed on AWS EC2 using Docker and Cloudflare Tunnel. See the full step-by-step guide in [`aws_deployment_guide.md`](aws_deployment_guide.md).

**Quick summary:**
1. Configure the server with Docker and an untracked `.env` containing the Gemini key.
2. Start AudioBot with Docker Compose. The published host port is bound to `127.0.0.1:80`.
3. Run Cloudflare Tunnel on the host and route the HTTPS hostname to `http://127.0.0.1:80`.

**Live instance:** [https://audiobot.getformcheck.com/](https://audiobot.getformcheck.com/)

> With `USE_LOCAL_WHISPER=False`, the app uses remote transcription and avoids loading Whisper into the EC2 instance's memory.

---

## Challenges & Lessons Learned

Deploying this to AWS was not straightforward — here's what I ran into and how I solved it:

- **Account restrictions** — My AWS account was temporarily restricted during setup, which blocked instance creation. Had to work through AWS support to get it resolved before deployment could continue.
- **Out of memory crashes** — The t2.micro only has 1GB of RAM. The Docker build kept failing mid-way. Fixed it by configuring 2GB of swap space on the instance, which gave the build enough headroom to complete.
- **Docker permission errors** — Had to add the `ubuntu` user to the Docker group and re-login for permissions to take effect. Simple fix but not obvious from the error message.
- **ffmpeg path issues** — Audio processing dependencies weren't resolving correctly inside the container on Linux. Traced it back to PATH configuration differences between local and the EC2 environment.

The main takeaway: cloud deployment failures are rarely about one thing. You have to read the error, isolate the layer (AWS, Docker, OS, app), fix it, and move on to the next one. It took longer than expected but got there.

---

## Tips for Best Results

- Use a headset microphone for cleaner audio capture
- Record in a quiet environment
- Make sure microphone permissions are granted in your browser/OS
- If the build fails on EC2 due to RAM, build the Docker image locally, push to Docker Hub, and pull it on the server

---

## Author

**Joseph Kamil** — AI/ML Engineer based in Los Angeles, CA

- GitHub: [@kamilj62](https://github.com/kamilj62)
- Email: kamilj@umich.edu

---

## License

MIT
