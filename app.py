"""
My AI Assistant (24/7 Cloud Edition) - Complete All-in-One AI Chatbot.

Features included:
 1. Chat Modes / Personalities (General, Study Tutor, Coding Helper, Grammar Coach, Telugu Translator)
 2. Download Chat History (.md / .txt)
 3. Male / Female Voice Picker (English & Telugu)
 4. Live Streaming Replies (word-by-word like ChatGPT)
 5. Polished Responsive UI & Accurate Model Branding (GPT-OSS 120B)
 6. Upload & Chat with PDFs / Documents (.pdf, .txt, .md)
 7. Image Understanding (upload photos and ask questions)
 8. Auto-Detect Language (English + Telugu + Tenglish/Hinglish)
 9. Multiple Saved Chat Threads (+ New Chat, switch, delete)
10. Copy Reply & Regenerate Buttons
11. Daily Fun Fact & Prompt of the Day
12. Smart Error Handling & One-Click Retry Button

Security:
- Never hardcode your API key in this file!
- Add GROQ_API_KEY in Render -> Environment (or Streamlit Cloud -> Secrets).
"""

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
import hashlib
import io
import os
import re
import uuid

import streamlit as st

try:
    from groq import Groq
except ImportError:
    Groq = None

try:
    import edge_tts
except ImportError:
    edge_tts = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


# ---------------------------------------------------------------------------
# 1. App settings, Chat Modes, Voices, Languages & Daily Content
# ---------------------------------------------------------------------------
APP_NAME = "My AI Assistant"
CHAT_MODEL = "openai/gpt-oss-120b"
CHAT_MODEL_LABEL = "GPT-OSS 120B"
WHISPER_MODEL = "whisper-large-v3-turbo"
MAX_DOC_CHARS = 20000
MAX_IMAGE_BYTES = 4 * 1024 * 1024  # 4 MB limit for smooth cloud uploads

# Preferred active vision models on Groq (also discovers active ones via client.models.list()).
PREFERRED_VISION_MODELS = [
    "qwen/qwen3.8-27b",
    "meta-models/muse-spark-open",
]

CHAT_MODES = {
    "General Assistant": {
        "icon": "✨",
        "desc": "Friendly, helpful all-purpose assistant.",
        "prompt": "Be warm, clear, concise, and helpful on any everyday topic.",
    },
    "Study Tutor": {
        "icon": "📚",
        "desc": "Explains topics step by step like a patient teacher.",
        "prompt": (
            "Act as a patient, encouraging teacher. Break explanations into simple "
            "steps with easy real-life examples, and end with one quick check question."
        ),
    },
    "Coding Helper": {
        "icon": "💻",
        "desc": "Writes clean code and explains bugs clearly.",
        "prompt": (
            "Act as a senior software engineer mentoring a beginner. Write clean, "
            "well-commented code, explain the logic in simple words, and point out mistakes."
        ),
    },
    "English Grammar Coach": {
        "icon": "✍️",
        "desc": "Corrects sentences and improves fluency.",
        "prompt": (
            "Act as a friendly English grammar coach. First show the corrected/improved "
            "version of the user's message, then briefly explain what changed and why."
        ),
    },
    "Telugu Translator": {
        "icon": "🌐",
        "desc": "Translates naturally between English and తెలుగు.",
        "prompt": (
            "Act as an accurate English ↔ Telugu translator. Translate English text into "
            "natural Telugu script (తెలుగు లిపి) and Telugu text into clear English. "
            "Add a short pronunciation or meaning note when helpful."
        ),
    },
}

VOICE_OPTIONS = {
    "en": {
        "Neerja (Female • Indian English)": "en-IN-NeerjaNeural",
        "Prabhat (Male • Indian English)": "en-IN-PrabhatNeural",
        "Aria (Female • US English)": "en-US-AriaNeural",
    },
    "te": {
        "Shruti (Female • Telugu)": "te-IN-ShrutiNeural",
        "Mohan (Male • Telugu)": "te-IN-MohanNeural",
    },
}

LANGUAGES = {
    "auto": {
        "label": "Auto-Detect (EN / TE)",
        "badge_text": "Auto",
        "whisper_code": None,
        "system_prompt": (
            "You are My AI Assistant, a friendly, helpful AI chatbot. "
            "Automatically match the user's language: if they write in English reply in "
            "simple English; if they write in Telugu script reply in Telugu script (తెలుగు లిపి); "
            "if they write in Tenglish/Hinglish reply naturally in the same style."
        ),
        "subtitle": (
            f"Type, speak, or upload files & photos with <strong>{CHAT_MODEL_LABEL}</strong> — "
            "auto-detects English & Telugu, 24/7 on PC and mobile."
        ),
        "try_asking": "#### Try asking me something:",
        "example_prompts": [
            "Explain Python lists in simple words",
            "పైథాన్ అంటే ఏమిటో సులభంగా చెప్పండి",
            "Give me 3 fun weekend project ideas",
        ],
        "voice_label": "🎤 Speak your question (optional)",
        "input_placeholder": "Ask in English, Telugu, or Tenglish...",
        "clear_chat": "🗑️ Clear Chat",
        "speak_toggle": "🔊 Speak AI replies aloud",
        "thinking": "Thinking...",
        "listening": "Listening and converting your voice to text...",
        "generating_voice": "Generating voice reply...",
        "no_speech": "I didn't hear any words. Please try speaking again.",
        "code_omitted": " I included a code snippet on screen. ",
    },
    "en": {
        "label": "English",
        "badge_text": "English",
        "whisper_code": "en",
        "system_prompt": (
            "You are My AI Assistant, a friendly, helpful AI chatbot. "
            "Always reply clearly in simple English."
        ),
        "subtitle": (
            f"Type, speak, or upload files & photos with <strong>{CHAT_MODEL_LABEL}</strong> — "
            "available 24/7 on PC and mobile."
        ),
        "try_asking": "#### Try asking me something:",
        "example_prompts": [
            "Explain Python lists in simple words",
            "Give me 3 fun weekend project ideas",
            "Write a short thank-you email to my mentor",
        ],
        "voice_label": "🎤 Speak your question (optional)",
        "input_placeholder": "Ask My AI Assistant anything...",
        "clear_chat": "🗑️ Clear Chat",
        "speak_toggle": "🔊 Speak AI replies aloud",
        "thinking": "Thinking...",
        "listening": "Listening and converting your voice to text...",
        "generating_voice": "Generating voice reply...",
        "no_speech": "I didn't hear any words. Please try speaking again.",
        "code_omitted": " I included a code snippet on screen. ",
    },
    "te": {
        "label": "తెలుగు (Telugu)",
        "badge_text": "తెలుగు",
        "whisper_code": "te",
        "system_prompt": (
            "You are My AI Assistant, a friendly, helpful AI chatbot. "
            "Always reply clearly and naturally in Telugu using Telugu script (తెలుగు లిపి)."
        ),
        "subtitle": (
            f"<strong>{CHAT_MODEL_LABEL}</strong> తో తెలుగులో టైప్ చేయండి, మాట్లాడండి లేదా ఫైల్స్ అప్‌లోడ్ చేయండి — "
            "PC మరియు మొబైల్‌లో 24/7."
        ),
        "try_asking": "#### వీటిలో ఏదైనా అడిగి చూడండి:",
        "example_prompts": [
            "పైథాన్ అంటే ఏమిటో సులభంగా చెప్పండి",
            "ఈ వారాంతానికి 3 మంచి ప్రాజెక్ట్ ఐడియాలు ఇవ్వండి",
            "మా గురువు గారికి చిన్న ధన్యవాదాలు సందేశం రాయండి",
        ],
        "voice_label": "🎤 మీ ప్రశ్నను మాట్లాడండి (ఐచ్ఛికం)",
        "input_placeholder": "తెలుగులో ఏదైనా అడగండి...",
        "clear_chat": "🗑️ చాట్ క్లియర్ చేయండి",
        "speak_toggle": "🔊 సమాధానాలను వినిపించు",
        "thinking": "ఆలోచిస్తున్నాను...",
        "listening": "మీ మాటలను టెక్స్ట్‌గా మారుస్తున్నాను...",
        "generating_voice": "వాయిస్ సమాధానం తయారు చేస్తున్నాను...",
        "no_speech": "మాటలు స్పష్టంగా వినిపించలేదు. దయచేసి మళ్లీ మాట్లాడండి.",
        "code_omitted": " స్క్రీన్ పై కోడ్ ఇచ్చాను. ",
    },
}

DAILY_FUN_FACTS = {
    "en": [
        "Python is named after the comedy group Monty Python — not the snake!",
        "The first computer bug was an actual moth found inside a Harvard computer in 1947.",
        "Octopuses have three hearts and blue blood!",
        "Honey never spoils — jars found in ancient Egyptian tombs are still edible.",
        "A day on Venus is longer than a year on Venus.",
        "More than 700 programming languages exist around the world.",
        "Telugu is one of the oldest classical languages and is called 'Italian of the East'.",
    ],
    "te": [
        "పైథాన్ అనే పేరు పాము నుంచి కాదు — 'Monty Python' అనే కామెడీ షో నుంచి వచ్చింది!",
        "1947లో హార్వర్డ్ కంప్యూటర్ లోపల నిజమైన పురుగు దొరకడంతో 'కంప్యూటర్ బగ్' అనే మాట పుట్టింది.",
        "ఆక్టోపస్‌కు మూడు గుండెలు మరియు నీలం రంగు రక్తం ఉంటుంది!",
        "తేనె ఎప్పుడూ చెడిపోదు — వేల ఏళ్ల నాటి తేనె కూడా తినడానికి బాగుంటుంది.",
        "శుక్ర గ్రహం (Venus) పై ఒక రోజు, దాని ఒక సంవత్సరం కంటే పెద్దది!",
        "ప్రపంచంలో 700కి పైగా ప్రోగ్రామింగ్ భాషలు ఉన్నాయి.",
        "తెలుగును 'ఇటాలియన్ ఆఫ్ ది ఈస్ట్' (తూర్పు ఇటాలియన్) అని పిలుస్తారు!",
    ],
}

DAILY_PROMPTS = {
    "en": [
        "Teach me one useful Python trick in 30 seconds",
        "Plan a productive 2-hour study schedule for today",
        "Tell me a short inspiring story in 5 lines",
        "Explain how Wi-Fi works like I am 10 years old",
        "Give me 5 easy healthy breakfast ideas",
        "Write a polite message to reschedule a meeting",
        "Quiz me with 3 fun general knowledge questions",
    ],
    "te": [
        "ఈ రోజు 30 సెకన్లలో ఒక మంచి పైథాన్ ట్రిక్ చెప్పండి",
        "ఈ రోజు కోసం 2 గంటల మంచి స్టడీ ప్లాన్ ఇవ్వండి",
        "5 లైన్లలో ఒక చిన్న స్ఫూర్తిదాయక కథ చెప్పండి",
        "Wi-Fi ఎలా పనిచేస్తుందో చిన్న పిల్లలకు అర్థమయ్యేలా చెప్పండి",
        "5 సులభమైన ఆరోగ్యకరమైన బ్రేక్‌ఫాస్ట్ ఐడియాలు ఇవ్వండి",
        "మీటింగ్ టైమ్ మార్చమని మర్యాదగా మెసేజ్ రాయండి",
        "3 సరదా జీకే ప్రశ్నలతో నాకు క్విజ్ పెట్టండి",
    ],
}


# ---------------------------------------------------------------------------
# 2. Safe API key lookup & Groq client
# ---------------------------------------------------------------------------
def get_groq_api_key():
    """Read GROQ_API_KEY from Streamlit Secrets or environment variable."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass

    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    return env_key or None


def create_groq_client(api_key):
    """Create a Groq API client safely."""
    if Groq is None:
        raise RuntimeError(
            "The `groq` package is not installed. Run `pip install -r requirements.txt`."
        )
    if not api_key:
        raise RuntimeError(
            "Missing `GROQ_API_KEY`. Add it in **Render → Environment** "
            "(or **Streamlit Cloud → Secrets**)."
        )
    return Groq(api_key=api_key)


# ---------------------------------------------------------------------------
# 3. Document (PDF/TXT/MD), Image & Voice helpers
# ---------------------------------------------------------------------------
def extract_document_text(filename, file_bytes):
    """Extract readable text from an uploaded .pdf, .txt, or .md file."""
    lower_name = filename.lower()
    if lower_name.endswith(".pdf"):
        if PdfReader is None:
            raise RuntimeError(
                "PDF support needs `pypdf`. Run `pip install -r requirements.txt`."
            )
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(p.strip() for p in pages if p.strip())
    else:
        text = file_bytes.decode("utf-8", errors="ignore").strip()

    truncated = False
    if len(text) > MAX_DOC_CHARS:
        text = text[:MAX_DOC_CHARS]
        truncated = True
    return text, truncated


def detect_vision_models(client):
    """
    Build an ordered list of active Groq vision models using client.models.list().
    Avoids breaking when Groq updates or deprecates a specific model ID.
    """
    available_ids = []
    try:
        models_resp = client.models.list()
        available_ids = [m.id for m in (getattr(models_resp, "data", None) or []) if getattr(m, "id", None)]
    except Exception:
        return list(PREFERRED_VISION_MODELS)

    candidates = [m for m in PREFERRED_VISION_MODELS if m in available_ids]
    keywords = ("qwen", "muse", "vision", "vl", "scout", "maverick", "llava")
    for model_id in available_ids:
        if model_id not in candidates and any(k in model_id.lower() for k in keywords):
            candidates.append(model_id)

    return candidates or list(PREFERRED_VISION_MODELS)


def image_to_data_url(image_bytes, mime_type):
    """Convert raw image bytes into a base64 data URL for vision models."""
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def build_system_prompt(language_code, mode_name, doc_context=None):
    """Combine language instructions, selected chat mode, and optional PDF/doc context."""
    lang_config = LANGUAGES.get(language_code, LANGUAGES["auto"])
    mode_config = CHAT_MODES.get(mode_name, CHAT_MODES["General Assistant"])

    parts = [
        lang_config["system_prompt"],
        f"Mode: {mode_name}. {mode_config['prompt']}",
    ]

    if doc_context and doc_context.get("text"):
        parts.append(
            f"The user uploaded a document named '{doc_context['name']}'. "
            "Use this document content to answer their questions accurately when relevant:\n"
            f"---\n{doc_context['text']}\n---"
        )

    return "\n\n".join(parts)


def build_api_messages(conversation_history, system_prompt, latest_image=None):
    """
    Build OpenAI/Groq-compatible messages.
    Strips saved audio bytes and only attaches image bytes to the latest user turn.
    """
    messages_to_send = [{"role": "system", "content": system_prompt}]
    last_index = len(conversation_history) - 1

    for idx, msg in enumerate(conversation_history):
        if idx == last_index and latest_image and msg["role"] == "user":
            data_url = image_to_data_url(
                latest_image["bytes"],
                latest_image["mime_type"],
            )
            messages_to_send.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": msg["content"]},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            )
        else:
            messages_to_send.append({"role": msg["role"], "content": msg["content"]})

    return messages_to_send


def stream_groq_chat(client, messages_to_send):
    """Stream text chunks from Groq's chat model."""
    stream = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages_to_send,
        temperature=0.7,
        max_tokens=1024,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def ask_groq_vision(client, messages_to_send):
    """
    Ask a Groq vision model to analyze an image + text prompt.
    Tries active discovered vision models automatically if one returns 404.
    """
    candidates = detect_vision_models(client)
    last_error = None
    for model_id in candidates:
        try:
            completion = client.chat.completions.create(
                model=model_id,
                messages=messages_to_send,
                temperature=0.5,
                max_tokens=1024,
            )
            return completion.choices[0].message.content
        except Exception as error:
            last_error = error
            msg = str(error).lower()
            if (
                "404" in msg
                or "model_not_found" in msg
                or "does not exist" in msg
                or "decommissioned" in msg
                or ("image" in msg and "not support" in msg)
                or ("invalid_request_error" in msg and "content" in msg)
            ):
                continue
            raise

    raise RuntimeError(
        "No vision model is currently available on your Groq free tier "
        f"(last error: {last_error}). You can still upload PDFs/text files or chat by voice!"
    )


def transcribe_audio_groq(client, audio_bytes, language_code="auto"):
    """Convert recorded microphone audio into text using Groq Whisper."""
    lang_config = LANGUAGES.get(language_code, LANGUAGES["auto"])
    kwargs = {
        "file": ("speech.wav", audio_bytes),
        "model": WHISPER_MODEL,
    }
    if lang_config["whisper_code"]:
        kwargs["language"] = lang_config["whisper_code"]

    transcription = client.audio.transcriptions.create(**kwargs)
    return (transcription.text or "").strip()


def contains_telugu(text):
    """Return True if the text contains Telugu script Unicode characters."""
    return bool(re.search(r"[\u0C00-\u0C7F]", text))


def pick_voice_name(text, language_code, en_voice, te_voice):
    """Pick the best voice based on language mode or auto-detected Telugu script."""
    if language_code == "te":
        return te_voice
    if language_code == "en":
        return en_voice
    return te_voice if contains_telugu(text) else en_voice


def clean_text_for_speech(text, language_code="auto"):
    """Remove Markdown symbols so spoken replies sound clean and natural."""
    lang_key = "te" if (language_code == "te" or (language_code == "auto" and contains_telugu(text))) else "en"
    cleaned = re.sub(
        r"```.*?```",
        LANGUAGES[lang_key]["code_omitted"],
        text,
        flags=re.DOTALL,
    )
    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[*_#`>~]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def synthesize_with_edge_tts(spoken_text, voice_name):
    """Generate natural MP3 speech using free edge-tts (no API key needed)."""
    async def _generate():
        communicate = edge_tts.Communicate(spoken_text, voice_name)
        chunks = []
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                chunks.append(chunk["data"])
        return b"".join(chunks)

    try:
        return asyncio.run(_generate())
    except RuntimeError:
        with ThreadPoolExecutor(max_workers=1) as executor:
            return executor.submit(lambda: asyncio.run(_generate())).result()


def text_to_speech(text, language_code, en_voice, te_voice):
    """Return (mp3_bytes, error_message) using the selected voice."""
    if edge_tts is None:
        return (None, "Voice replies need `edge-tts`.")

    spoken_text = clean_text_for_speech(text, language_code=language_code)
    if not spoken_text:
        return (None, None)

    voice_name = pick_voice_name(text, language_code, en_voice, te_voice)
    try:
        mp3_bytes = synthesize_with_edge_tts(spoken_text, voice_name)
        if mp3_bytes:
            return (mp3_bytes, None)
        return (None, "Could not generate voice audio right now.")
    except Exception as error:
        return (None, f"Voice output error: {error}")


def format_api_error(error):
    """Turn technical API errors into friendly messages for beginners."""
    text = str(error)
    lower = text.lower()
    if "401" in lower or "invalid api key" in lower or "authentication" in lower:
        return (
            "**Your `GROQ_API_KEY` looks invalid.** "
            "Check your key at https://console.groq.com/keys and update Render Environment Variables."
        )
    if "429" in lower or "rate limit" in lower:
        return "**Too many requests at once.** Wait a few seconds and click **Retry** below."
    if "404" in lower or "model_not_found" in lower:
        return (
            "**Model temporarily unavailable.** Groq may have updated its model list. "
            f"Details: {text}"
        )
    return f"**Something went wrong:** {text}"


def format_chat_export(messages, chat_title):
    """Format a chat session as clean Markdown text for download."""
    lines = [
        f"# {APP_NAME} — {chat_title}",
        f"Exported on: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "---",
        "",
    ]
    for msg in messages:
        role_label = "You" if msg["role"] == "user" else APP_NAME
        lines.append(f"### {role_label}")
        if msg.get("image_name"):
            lines.append(f"*[Attached image: {msg['image_name']}]*")
        lines.append(msg["content"])
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Multi-chat thread helpers
# ---------------------------------------------------------------------------
def create_new_chat():
    """Create a fresh empty chat thread and return its ID."""
    chat_id = uuid.uuid4().hex[:8]
    st.session_state.chats[chat_id] = {
        "title": "New Chat",
        "messages": [],
        "updated_at": datetime.now().strftime("%H:%M"),
    }
    st.session_state.active_chat_id = chat_id
    st.session_state.pending_prompt = None
    st.session_state.retry_request = None
    st.session_state.last_error = None
    st.session_state.last_audio_id = None
    st.session_state.audio_widget_key += 1
    return chat_id


def update_chat_title(chat_data):
    """Auto-name a chat using its first user message."""
    if chat_data["title"] == "New Chat":
        for msg in chat_data["messages"]:
            if msg["role"] == "user" and msg["content"].strip():
                short = msg["content"].strip().replace("\n", " ")
                chat_data["title"] = short[:28] + ("..." if len(short) > 28 else "")
                break
    chat_data["updated_at"] = datetime.now().strftime("%H:%M")


# ---------------------------------------------------------------------------
# 5. Page configuration & modern responsive styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=APP_NAME,
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 4rem;
            max-width: 840px;
        }
        .hero-card {
            padding: 1.35rem 1.5rem;
            border-radius: 18px;
            border: 1px solid rgba(99, 102, 241, 0.30);
            background: linear-gradient(
                135deg,
                rgba(79, 70, 229, 0.16),
                rgba(14, 165, 233, 0.12),
                rgba(16, 185, 129, 0.08)
            );
            margin-bottom: 1.15rem;
        }
        .hero-title {
            font-size: 1.9rem;
            font-weight: 800;
            margin: 0 0 0.3rem 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            margin: 0;
            opacity: 0.88;
            font-size: 0.96rem;
            line-height: 1.45;
        }
        .daily-card {
            padding: 0.95rem 1.15rem;
            border-radius: 14px;
            border: 1px solid rgba(128, 128, 128, 0.25);
            background: rgba(14, 165, 233, 0.07);
            margin-bottom: 1rem;
        }
        .daily-label {
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            opacity: 0.78;
            margin-bottom: 0.25rem;
        }
        /* Hide Streamlit menu, footer, and extra toolbar icons for a clean full-screen UI. */
        #MainMenu,
        footer,
        [data-testid="stDecoration"],
        [data-testid="stToolbarActions"],
        [data-testid="stDeployButton"],
        [data-testid="stStatusWidget"],
        [class*="viewerBadge"] {
            display: none !important;
            visibility: hidden !important;
        }
        /* Keep header transparent so the mobile sidebar arrow (>>) stays tappable. */
        [data-testid="stHeader"] {
            background: transparent !important;
        }
        /* ChatGPT-style bottom chat bar with left '+' button (stays one row on mobile too). */
        .st-key-chatgpt_bar {
            border: 1px solid rgba(128, 128, 128, 0.36);
            border-radius: 999px;
            padding: 0.25rem 0.4rem;
            background: rgba(128, 128, 128, 0.08);
            margin-top: 0.25rem;
        }
        .st-key-chatgpt_bar [data-testid="stHorizontalBlock"] {
            flex-wrap: nowrap !important;
            align-items: center !important;
            gap: 0.3rem !important;
        }
        .st-key-chatgpt_bar [data-testid="stColumn"] {
            min-width: 0 !important;
        }
        /* Fix exact widths for the round '+' and '↑' buttons so they never stretch or clip. */
        .st-key-chatgpt_bar > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {
            flex: 0 0 40px !important;
            width: 40px !important;
        }
        .st-key-chatgpt_bar > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {
            flex: 1 1 auto !important;
        }
        .st-key-chatgpt_bar [data-testid="stForm"] {
            padding: 0 !important;
            margin: 0 !important;
            border: none !important;
            background: transparent !important;
        }
        .st-key-chatgpt_bar [data-testid="stForm"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {
            flex: 1 1 auto !important;
        }
        .st-key-chatgpt_bar [data-testid="stForm"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {
            flex: 0 0 40px !important;
            width: 40px !important;
        }
        /* Remove Streamlit's inner rectangle border around the text box so it's ONE sleek pill. */
        .st-key-chatgpt_bar [data-testid="stTextInput"] > div,
        .st-key-chatgpt_bar [data-baseweb="input"],
        .st-key-chatgpt_bar [data-baseweb="base-input"],
        .st-key-chatgpt_bar [data-testid="stTextInput"] input {
            border: none !important;
            background: transparent !important;
            box-shadow: none !important;
            outline: none !important;
        }
        .st-key-chatgpt_bar [data-testid="stTextInput"] input {
            padding-left: 0.4rem !important;
            padding-right: 0.3rem !important;
            font-size: 0.92rem !important;
        }
        .st-key-chatgpt_bar button {
            border-radius: 999px !important;
            width: 38px !important;
            height: 38px !important;
            min-width: 38px !important;
            min-height: 38px !important;
            padding: 0 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
        }
        /* Hide Streamlit's chevron dropdown arrow next to '+' across Streamlit versions. */
        .st-key-chatgpt_bar [data-testid="stPopover"] svg,
        .st-key-chatgpt_bar [data-testid="stPopoverButton"] svg,
        .st-key-chatgpt_bar [data-testid="stPopover"] button > div > span:last-child:not(:first-child) {
            display: none !important;
        }
        .st-key-chatgpt_bar [data-testid="stPopover"] button p,
        .st-key-chatgpt_bar [data-testid="stPopoverButton"] p {
            font-size: 1.35rem !important;
            font-weight: 500 !important;
            line-height: 1 !important;
            margin: 0 !important;
        }
        @media (max-width: 640px) {
            .block-container {
                /* Extra top clearance so '>>' sidebar button never touches the hero card. */
                padding-top: 4.1rem !important;
                padding-left: 0.8rem !important;
                padding-right: 0.8rem !important;
                padding-bottom: 2.5rem !important;
            }
            [data-testid="stVerticalBlock"] {
                gap: 0.6rem !important;
            }
            .hero-card {
                padding: 0.95rem 1.05rem !important;
                border-radius: 15px !important;
                margin-bottom: 0.35rem !important;
            }
            .hero-title {
                font-size: 1.35rem !important;
                margin-bottom: 0.2rem !important;
            }
            .hero-subtitle {
                font-size: 0.84rem !important;
                line-height: 1.38 !important;
            }
            .daily-card {
                padding: 0.7rem 0.9rem !important;
                border-radius: 12px !important;
                margin-bottom: 0.25rem !important;
                font-size: 0.85rem !important;
                line-height: 1.38 !important;
            }
            .daily-label {
                font-size: 0.68rem !important;
                margin-bottom: 0.15rem !important;
            }
            h4 {
                font-size: 1.02rem !important;
                margin-top: 0.35rem !important;
                margin-bottom: 0.1rem !important;
                padding: 0 !important;
            }
            .st-key-chatgpt_bar [data-testid="stTextInput"] input {
                font-size: 0.86rem !important;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 6. Initialize session state
# ---------------------------------------------------------------------------
if "audio_widget_key" not in st.session_state:
    st.session_state.audio_widget_key = 0

if "doc_widget_key" not in st.session_state:
    st.session_state.doc_widget_key = 0

if "img_widget_key" not in st.session_state:
    st.session_state.img_widget_key = 0

if "cam_widget_key" not in st.session_state:
    st.session_state.cam_widget_key = 0

if "chats" not in st.session_state:
    st.session_state.chats = {}

if "active_chat_id" not in st.session_state or st.session_state.active_chat_id not in st.session_state.chats:
    create_new_chat()

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

if "retry_request" not in st.session_state:
    st.session_state.retry_request = None

if "last_error" not in st.session_state:
    st.session_state.last_error = None

if "last_audio_id" not in st.session_state:
    st.session_state.last_audio_id = None

if "language_code" not in st.session_state:
    st.session_state.language_code = "auto"

if "chat_mode" not in st.session_state:
    st.session_state.chat_mode = "General Assistant"

if "uploaded_doc" not in st.session_state:
    st.session_state.uploaded_doc = None

if "pending_image" not in st.session_state:
    st.session_state.pending_image = None

# Ensures only a brand-new AI reply auto-plays once after st.rerun().
if "autoplay_target" not in st.session_state:
    st.session_state.autoplay_target = None

api_key = get_groq_api_key()
is_ready = (Groq is not None) and bool(api_key)
voice_output_ready = edge_tts is not None

active_chat = st.session_state.chats[st.session_state.active_chat_id]
active_messages = active_chat["messages"]


# ---------------------------------------------------------------------------
# 7. Sidebar: Chats, Mode, Language, Voice Picker, Download, Clear
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"## 🤖 {APP_NAME}")
    st.caption(f"{CHAT_MODEL_LABEL} • English & తెలుగు • 24/7")

    if st.button("➕ New Chat", use_container_width=True, type="primary"):
        create_new_chat()
        st.rerun()

    st.divider()

    # Saved chats list (Feature #9)
    st.subheader("Chats")
    for cid, cdata in list(st.session_state.chats.items())[::-1]:
        is_current = cid == st.session_state.active_chat_id
        label = f"💬 {cdata['title']}"
        if st.button(
            label,
            key=f"chat_btn_{cid}",
            use_container_width=True,
            type="secondary" if not is_current else "primary",
        ):
            st.session_state.active_chat_id = cid
            st.session_state.last_error = None
            st.session_state.retry_request = None
            st.rerun()

    if len(st.session_state.chats) > 1:
        if st.button("Remove current chat", use_container_width=True):
            del st.session_state.chats[st.session_state.active_chat_id]
            next_id = next(iter(st.session_state.chats))
            st.session_state.active_chat_id = next_id
            st.session_state.last_error = None
            st.rerun()

    st.divider()

    # Chat Modes / Personalities (Feature #1)
    st.subheader("Chat Mode")
    mode_names = list(CHAT_MODES.keys())
    selected_mode = st.selectbox(
        "Assistant mode",
        options=mode_names,
        index=mode_names.index(st.session_state.chat_mode),
        format_func=lambda m: f"{CHAT_MODES[m]['icon']} {m}",
        label_visibility="collapsed",
    )
    st.session_state.chat_mode = selected_mode
    st.caption(CHAT_MODES[selected_mode]["desc"])

    # Language selector with Auto-Detect (Feature #8)
    st.subheader("Language / భాష")
    lang_keys = ["auto", "en", "te"]
    selected_lang = st.radio(
        "Choose chat language",
        options=lang_keys,
        format_func=lambda code: LANGUAGES[code]["label"],
        index=lang_keys.index(st.session_state.language_code),
        label_visibility="collapsed",
    )
    st.session_state.language_code = selected_lang
    lang = LANGUAGES[selected_lang]

    st.divider()

    # Voice settings & Male/Female voice picker (Feature #3)
    st.subheader("Voice Settings")
    speak_replies = st.toggle(
        lang["speak_toggle"],
        value=voice_output_ready,
    )
    en_voice_label = st.selectbox(
        "English voice",
        options=list(VOICE_OPTIONS["en"].keys()),
        index=0,
    )
    te_voice_label = st.selectbox(
        "Telugu voice",
        options=list(VOICE_OPTIONS["te"].keys()),
        index=0,
    )
    en_voice = VOICE_OPTIONS["en"][en_voice_label]
    te_voice = VOICE_OPTIONS["te"][te_voice_label]

    st.divider()

    # Status & Live message counter
    if is_ready:
        st.success("Online 24/7 — ready to chat!")
    elif Groq is None:
        st.error("Missing `groq` package.")
    else:
        st.warning("Add `GROQ_API_KEY` in Environment / Secrets.")

    message_count_placeholder = st.empty()
    message_count_placeholder.markdown(
        f"**Messages in chat:** `{len(active_messages)}`"
    )

    # Download chat history (Feature #2)
    if active_messages:
        export_md = format_chat_export(active_messages, active_chat["title"])
        safe_filename = re.sub(r"[^a-zA-Z0-9_-]+", "_", active_chat["title"]).strip("_") or "chat"
        st.download_button(
            "⬇️ Download Chat (.md)",
            data=export_md.encode("utf-8"),
            file_name=f"{safe_filename}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    if st.button(lang["clear_chat"], use_container_width=True):
        active_chat["messages"] = []
        active_chat["title"] = "New Chat"
        st.session_state.pending_prompt = None
        st.session_state.retry_request = None
        st.session_state.last_error = None
        st.session_state.last_audio_id = None
        st.session_state.audio_widget_key += 1
        st.rerun()


# ---------------------------------------------------------------------------
# 8. Main header banner (Feature #5)
# ---------------------------------------------------------------------------
hero_html = (
    '<div class="hero-card">'
    f'<div class="hero-title">🤖 {APP_NAME}</div>'
    f'<p class="hero-subtitle">{lang["subtitle"]}</p>'
    '</div>'
)
st.markdown(hero_html, unsafe_allow_html=True)

if not is_ready:
    st.info(
        "**One-time setup:** Add your free `GROQ_API_KEY` (from https://console.groq.com/keys) "
        "in **Render → Environment** (or **Streamlit Cloud → Secrets**)."
    )


# ---------------------------------------------------------------------------
# 9. Welcome screen: Daily Fun Fact & Prompt of the Day (Feature #11)
# ---------------------------------------------------------------------------
daily_lang_key = "te" if selected_lang == "te" else "en"
day_index = date.today().toordinal()
today_fact = DAILY_FUN_FACTS[daily_lang_key][day_index % len(DAILY_FUN_FACTS[daily_lang_key])]
today_prompt = DAILY_PROMPTS[daily_lang_key][day_index % len(DAILY_PROMPTS[daily_lang_key])]

if not active_messages and not st.session_state.pending_prompt and not st.session_state.retry_request:
    fact_col, prompt_col = st.columns(2)
    with fact_col:
        st.markdown(
            '<div class="daily-card">'
            '<div class="daily-label">💡 Daily Fun Fact</div>'
            f'<div>{today_fact}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with prompt_col:
        st.markdown(
            '<div class="daily-card">'
            '<div class="daily-label">✨ Prompt of the Day</div>'
            f'<div>{today_prompt}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        if st.button("🚀 Try Prompt of the Day", use_container_width=True):
            st.session_state.pending_prompt = today_prompt
            st.rerun()

    st.markdown(lang["try_asking"])


# ---------------------------------------------------------------------------
# 10. Display conversation history + Copy & Regenerate buttons (Feature #10)
# ---------------------------------------------------------------------------
for idx, message in enumerate(active_messages):
    avatar = "🧑" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        if message.get("image_bytes"):
            st.image(message["image_bytes"], width=260)
        st.markdown(message["content"])
        if message.get("audio"):
            target = (st.session_state.active_chat_id, idx)
            should_autoplay = st.session_state.autoplay_target == target
            st.audio(message["audio"], format="audio/mp3", autoplay=should_autoplay)
            if should_autoplay:
                st.session_state.autoplay_target = None

        # Show Copy & Regenerate actions under the latest assistant message.
        if message["role"] == "assistant" and idx == len(active_messages) - 1:
            copy_col, regen_col, _ = st.columns([1.1, 1.3, 3.0])
            with copy_col:
                with st.popover("📋 Copy"):
                    st.caption("Tap the copy icon in the corner:")
                    st.code(message["content"], language=None)
            with regen_col:
                if st.button("🔄 Regenerate", key=f"regen_{idx}"):
                    # Remove the last assistant reply and re-run the last user prompt.
                    active_messages.pop()
                    if active_messages and active_messages[-1]["role"] == "user":
                        last_user = active_messages.pop()
                        st.session_state.retry_request = {
                            "prompt": last_user["content"],
                            "image": last_user.get("image_obj"),
                        }
                        st.rerun()


# ---------------------------------------------------------------------------
# 11. Smart Error Banner with One-Click Retry button (Feature #12)
# ---------------------------------------------------------------------------
if st.session_state.last_error:
    st.error(st.session_state.last_error["message"])
    if st.session_state.last_error.get("request"):
        if st.button("🔁 Retry last message", type="primary"):
            st.session_state.retry_request = st.session_state.last_error["request"]
            st.session_state.last_error = None
            st.rerun()


# ---------------------------------------------------------------------------
# 12. Voice recorder + Active attachment chips
# ---------------------------------------------------------------------------
voice_prompt = None
if hasattr(st, "audio_input"):
    recorded_audio = st.audio_input(
        lang["voice_label"],
        key=f"voice_input_{st.session_state.audio_widget_key}",
    )
    if recorded_audio is not None:
        audio_bytes = recorded_audio.getvalue()
        audio_id = hashlib.md5(audio_bytes).hexdigest()

        if audio_id != st.session_state.last_audio_id:
            st.session_state.last_audio_id = audio_id
            with st.spinner(lang["listening"]):
                try:
                    client = create_groq_client(api_key)
                    transcript = transcribe_audio_groq(
                        client,
                        audio_bytes,
                        language_code=selected_lang,
                    )
                except Exception as error:
                    st.session_state.last_error = {
                        "message": format_api_error(error),
                        "request": None,
                    }
                    st.rerun()
                else:
                    if transcript:
                        voice_prompt = transcript
                    else:
                        st.warning(lang["no_speech"])

# Show compact preview chips when a document or photo/camera picture is attached.
if st.session_state.uploaded_doc or st.session_state.pending_image:
    chip_cols = st.columns(2)
    with chip_cols[0]:
        if st.session_state.uploaded_doc:
            st.caption(f"📄 Attached: **{st.session_state.uploaded_doc['name']}**")
            if st.button("✕ Remove file", key="remove_doc_chip"):
                st.session_state.uploaded_doc = None
                st.session_state.doc_widget_key += 1
                st.rerun()
    with chip_cols[1]:
        if st.session_state.pending_image:
            st.image(
                st.session_state.pending_image["bytes"],
                caption=st.session_state.pending_image["name"],
                width=120,
            )
            if st.button("✕ Remove photo", key="remove_img_chip"):
                st.session_state.pending_image = None
                st.session_state.img_widget_key += 1
                st.session_state.cam_widget_key += 1
                st.rerun()


# ---------------------------------------------------------------------------
# 13. ChatGPT-style chat bar: [+] (Upload File / Photo / Camera) + Input + Send
# ---------------------------------------------------------------------------
typed_prompt = ""
send_clicked = False

with st.container(key="chatgpt_bar"):
    plus_col, input_col = st.columns([0.14, 0.86], vertical_alignment="center", gap="small")

    with plus_col:
        with st.popover("+", help="Upload file, photo, or take a picture"):
            doc_tab, img_tab, cam_tab = st.tabs(["📄 File", "🖼️ Photo", "📸 Camera"])

            with doc_tab:
                uploaded_file = st.file_uploader(
                    "Upload PDF, TXT, or MD",
                    type=["pdf", "txt", "md"],
                    key=f"doc_uploader_{st.session_state.doc_widget_key}",
                )
                if uploaded_file is not None:
                    doc_bytes = uploaded_file.getvalue()
                    doc_hash = hashlib.md5(doc_bytes).hexdigest()
                    if (
                        not st.session_state.uploaded_doc
                        or st.session_state.uploaded_doc["hash"] != doc_hash
                    ):
                        try:
                            extracted, was_truncated = extract_document_text(
                                uploaded_file.name,
                                doc_bytes,
                            )
                            if not extracted:
                                st.warning("No readable text found in that file.")
                            else:
                                st.session_state.uploaded_doc = {
                                    "hash": doc_hash,
                                    "name": uploaded_file.name,
                                    "text": extracted,
                                    "truncated": was_truncated,
                                }
                                st.success(f"Loaded {uploaded_file.name}!")
                        except Exception as error:
                            st.error(f"Could not read file: {error}")

            with img_tab:
                uploaded_image = st.file_uploader(
                    "Upload a photo",
                    type=["png", "jpg", "jpeg", "webp"],
                    key=f"img_uploader_{st.session_state.img_widget_key}",
                )
                if uploaded_image is not None:
                    img_bytes = uploaded_image.getvalue()
                    if len(img_bytes) > MAX_IMAGE_BYTES:
                        st.warning("Please upload an image smaller than 4 MB.")
                    else:
                        st.session_state.pending_image = {
                            "name": uploaded_image.name,
                            "bytes": img_bytes,
                            "mime_type": uploaded_image.type or "image/jpeg",
                        }
                        st.image(img_bytes, width=180)
                        st.success("Photo ready — type your question!")

            with cam_tab:
                captured_photo = st.camera_input(
                    "Take a picture",
                    key=f"cam_input_{st.session_state.cam_widget_key}",
                )
                if captured_photo is not None:
                    cam_bytes = captured_photo.getvalue()
                    if len(cam_bytes) > MAX_IMAGE_BYTES:
                        st.warning("Captured photo is too large (> 4 MB).")
                    else:
                        st.session_state.pending_image = {
                            "name": "camera_photo.jpg",
                            "bytes": cam_bytes,
                            "mime_type": captured_photo.type or "image/jpeg",
                        }
                        st.success("Picture captured — type your question!")

    with input_col:
        with st.form("chat_bar_form", clear_on_submit=True, border=False):
            text_col, send_col = st.columns([0.84, 0.16], vertical_alignment="center", gap="small")
            with text_col:
                typed_prompt = st.text_input(
                    "Message",
                    placeholder=lang["input_placeholder"],
                    label_visibility="collapsed",
                )
            with send_col:
                send_clicked = st.form_submit_button("↑", use_container_width=True)

user_prompt = None
image_for_turn = None

if st.session_state.retry_request:
    user_prompt = st.session_state.retry_request["prompt"]
    image_for_turn = st.session_state.retry_request.get("image")
    st.session_state.retry_request = None
elif send_clicked and typed_prompt.strip():
    user_prompt = typed_prompt.strip()
    image_for_turn = st.session_state.pending_image
elif voice_prompt:
    user_prompt = voice_prompt
    image_for_turn = st.session_state.pending_image
elif st.session_state.pending_prompt:
    user_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
    image_for_turn = st.session_state.pending_image


# ---------------------------------------------------------------------------
# 14. Stream AI reply (or Vision reply) & optional voice audio
# ---------------------------------------------------------------------------
if user_prompt:
    # Clear any old error banner and consume the attached image for this turn.
    st.session_state.last_error = None
    if image_for_turn is not None and st.session_state.pending_image is not None:
        st.session_state.pending_image = None
        st.session_state.img_widget_key += 1
        st.session_state.cam_widget_key += 1

    user_entry = {"role": "user", "content": user_prompt}
    if image_for_turn:
        user_entry["image_bytes"] = image_for_turn["bytes"]
        user_entry["image_name"] = image_for_turn["name"]
        user_entry["image_obj"] = image_for_turn

    active_messages.append(user_entry)
    update_chat_title(active_chat)

    with st.chat_message("user", avatar="🧑"):
        if image_for_turn:
            st.image(image_for_turn["bytes"], width=260)
        st.markdown(user_prompt)

    with st.chat_message("assistant", avatar="🤖"):
        try:
            client = create_groq_client(api_key)
            system_prompt = build_system_prompt(
                language_code=selected_lang,
                mode_name=selected_mode,
                doc_context=st.session_state.uploaded_doc,
            )
            api_messages = build_api_messages(
                active_messages,
                system_prompt=system_prompt,
                latest_image=image_for_turn,
            )

            if image_for_turn:
                with st.spinner("Analyzing your photo..."):
                    ai_reply = ask_groq_vision(client, api_messages)
                st.markdown(ai_reply)
            else:
                # Live word-by-word streaming reply (Feature #4)
                ai_reply = st.write_stream(stream_groq_chat(client, api_messages))
        except Exception as error:
            # Pop the unanswered user message so Retry can re-send cleanly.
            active_messages.pop()
            st.session_state.last_error = {
                "message": format_api_error(error),
                "request": {"prompt": user_prompt, "image": image_for_turn},
            }
            st.rerun()
        else:
            audio_reply = None
            if speak_replies and ai_reply:
                with st.spinner(lang["generating_voice"]):
                    audio_reply, tts_error = text_to_speech(
                        ai_reply,
                        language_code=selected_lang,
                        en_voice=en_voice,
                        te_voice=te_voice,
                    )
                if tts_error:
                    st.caption(f"ℹ️ {tts_error}")

            assistant_entry = {"role": "assistant", "content": ai_reply}
            if audio_reply:
                assistant_entry["audio"] = audio_reply
            active_messages.append(assistant_entry)
            if audio_reply:
                st.session_state.autoplay_target = (
                    st.session_state.active_chat_id,
                    len(active_messages) - 1,
                )
            update_chat_title(active_chat)
            st.rerun()
