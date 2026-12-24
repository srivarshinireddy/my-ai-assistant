"""
My AI Assistant (24/7 Cloud Edition) - English & Telugu Text + Voice Chatbot.

Designed for free 24/7 hosting on Streamlit Community Cloud so your friends
and family can use ONE permanent link anytime — even when your laptop is OFF!

Built with:
- Streamlit (modern web UI + mic button + free 24/7 hosting)
- Groq API free tier (fast Llama 3.3 70B chat + Whisper voice-to-text)
- edge-tts (free, natural Telugu & English voice replies)

Security:
- Never hardcode your API key in this file!
- Add GROQ_API_KEY inside Streamlit Cloud -> App Settings -> Secrets.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import re

import streamlit as st

try:
    from groq import Groq
except ImportError:
    Groq = None

try:
    import edge_tts
except ImportError:
    edge_tts = None


# ---------------------------------------------------------------------------
# 1. App settings & Language packs (English + Telugu)
# ---------------------------------------------------------------------------
APP_NAME = "My AI Assistant"
CHAT_MODEL = "llama-3.3-70b-versatile"
WHISPER_MODEL = "whisper-large-v3-turbo"

LANGUAGES = {
    "en": {
        "label": "English",
        "whisper_code": "en",
        # Natural free voice for edge-tts (alternatives: "en-US-AriaNeural", "en-IN-PrabhatNeural")
        "edge_voice": "en-IN-NeerjaNeural",
        "system_prompt": (
            "You are My AI Assistant, a friendly, helpful AI chatbot. "
            "Always reply clearly in simple English."
        ),
        "subtitle": (
            "Type or speak with <strong>Llama 3.3</strong> in English or Telugu — "
            "available 24/7 on PC and mobile."
        ),
        "badge_ready": "● Online 24/7 (English)",
        "badge_setup": "● Setup Needed",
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
        "whisper_code": "te",
        # Natural free Telugu voice (alternative: "te-IN-MohanNeural" for male voice)
        "edge_voice": "te-IN-ShrutiNeural",
        "system_prompt": (
            "You are My AI Assistant, a friendly, helpful AI chatbot. "
            "Always reply clearly and naturally in Telugu using Telugu script (తెలుగు లిపి)."
        ),
        "subtitle": (
            "<strong>Llama 3.3</strong> తో తెలుగులో టైప్ చేయండి లేదా మాట్లాడండి — "
            "PC మరియు మొబైల్‌లో 24/7 అందుబాటులో ఉంటుంది."
        ),
        "badge_ready": "● ఆన్‌లైన్ 24/7 (తెలుగు)",
        "badge_setup": "● సెటప్ అవసరం",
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


# ---------------------------------------------------------------------------
# 2. Safe API key lookup (Streamlit Secrets or environment variable only)
# ---------------------------------------------------------------------------
def get_groq_api_key():
    """
    Read GROQ_API_KEY from Streamlit Secrets (on Streamlit Cloud) or from the
    GROQ_API_KEY environment variable (when testing locally).
    Returns None if not configured.
    """
    try:
        secret_key = st.secrets.get("GROQ_API_KEY")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        # No secrets.toml file exists locally — fall back to environment variable.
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
# 3. Chat & Voice helpers
# ---------------------------------------------------------------------------
def ask_groq(client, conversation_history, language_code="en"):
    """Send conversation history (text only) to Groq's Llama 3.3 model."""
    lang_config = LANGUAGES.get(language_code, LANGUAGES["en"])

    # Never send raw audio bytes to the chat model.
    clean_history = [
        {"role": message["role"], "content": message["content"]}
        for message in conversation_history
    ]

    messages_to_send = [
        {"role": "system", "content": lang_config["system_prompt"]}
    ] + clean_history

    completion = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages_to_send,
        temperature=0.7,
        max_tokens=1024,
    )
    return completion.choices[0].message.content


def transcribe_audio_groq(client, audio_bytes, language_code="en"):
    """Convert recorded microphone audio into text using Groq Whisper."""
    lang_config = LANGUAGES.get(language_code, LANGUAGES["en"])
    transcription = client.audio.transcriptions.create(
        file=("speech.wav", audio_bytes),
        model=WHISPER_MODEL,
        language=lang_config["whisper_code"],
    )
    return (transcription.text or "").strip()


def clean_text_for_speech(text, language_code="en"):
    """Remove Markdown symbols so spoken replies sound clean and natural."""
    lang_config = LANGUAGES.get(language_code, LANGUAGES["en"])
    cleaned = re.sub(
        r"```.*?```",
        lang_config["code_omitted"],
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


def text_to_speech(text, language_code="en"):
    """Return (mp3_bytes, error_message) for the chosen language."""
    if edge_tts is None:
        return (
            None,
            "Voice replies need `edge-tts`. Add it to `requirements.txt` and redeploy.",
        )

    spoken_text = clean_text_for_speech(text, language_code=language_code)
    if not spoken_text:
        return (None, None)

    lang_config = LANGUAGES.get(language_code, LANGUAGES["en"])
    try:
        mp3_bytes = synthesize_with_edge_tts(spoken_text, lang_config["edge_voice"])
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
            "Check your key at https://console.groq.com/keys and update Streamlit Secrets."
        )
    if "429" in lower or "rate limit" in lower:
        return "**Too many requests at once.** Please wait a few seconds and try again."
    return f"**Something went wrong:** {text}"


# ---------------------------------------------------------------------------
# 4. Page configuration & modern styling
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
            padding-bottom: 3rem;
            max-width: 820px;
        }
        .hero-card {
            padding: 1.25rem 1.5rem;
            border-radius: 16px;
            border: 1px solid rgba(128, 128, 128, 0.25);
            background: linear-gradient(
                135deg,
                rgba(79, 70, 229, 0.12),
                rgba(14, 165, 233, 0.10)
            );
            margin-bottom: 1.25rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            margin: 0;
            opacity: 0.85;
            font-size: 0.96rem;
        }
        .status-badge {
            display: inline-block;
            margin-top: 0.65rem;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            border: 1px solid rgba(128, 128, 128, 0.3);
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
        @media (max-width: 640px) {
            .block-container {
                padding-top: 3.5rem;
                padding-left: 0.9rem;
                padding-right: 0.9rem;
                padding-bottom: 5.5rem;
            }
            .hero-title {
                font-size: 1.45rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 5. Initialize session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

if "last_audio_id" not in st.session_state:
    st.session_state.last_audio_id = None

if "audio_widget_key" not in st.session_state:
    st.session_state.audio_widget_key = 0

if "language_code" not in st.session_state:
    st.session_state.language_code = "en"

api_key = get_groq_api_key()
is_ready = (Groq is not None) and bool(api_key)
voice_output_ready = edge_tts is not None


# ---------------------------------------------------------------------------
# 6. Sidebar: Language selector, status, voice settings, Clear Chat
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"## 🤖 {APP_NAME}")
    st.caption("English & తెలుగు • 24/7 Online • Voice & Text")
    st.divider()

    st.subheader("Language / భాష")
    selected_lang = st.radio(
        "Choose chat language",
        options=["en", "te"],
        format_func=lambda code: LANGUAGES[code]["label"],
        index=0 if st.session_state.language_code == "en" else 1,
        label_visibility="collapsed",
    )
    st.session_state.language_code = selected_lang
    lang = LANGUAGES[selected_lang]
    st.divider()

    st.subheader("Status")
    if is_ready:
        st.success("Online 24/7 — ready to chat!")
    elif Groq is None:
        st.error("Missing `groq` package. Run `pip install -r requirements.txt`.")
    else:
        st.warning("Add `GROQ_API_KEY` in Streamlit Cloud Secrets to start chatting.")

    message_count_placeholder = st.empty()
    message_count_placeholder.markdown(
        f"**Messages in chat:** `{len(st.session_state.messages)}`"
    )
    st.divider()

    st.subheader("Voice Settings")
    speak_replies = st.toggle(
        lang["speak_toggle"],
        value=voice_output_ready,
        help="Reads each new AI reply out loud in English or Telugu.",
    )
    if voice_output_ready and is_ready:
        st.caption("🎤 Voice input & 🔊 natural Telugu/English replies ready.")
    elif not voice_output_ready:
        st.caption("Install `edge-tts` to enable spoken replies.")
    st.divider()

    if st.button(lang["clear_chat"], use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.session_state.last_audio_id = None
        st.session_state.audio_widget_key += 1
        st.rerun()

    st.divider()
    st.markdown(
        "**Quick Tips**\n"
        "- Switch between **English** and **తెలుగు** anytime.\n"
        "- Works on **PC & Mobile** (mic works over HTTPS!).\n"
        "- Each visitor gets their own private chat session."
    )


# ---------------------------------------------------------------------------
# 7. Main header
# ---------------------------------------------------------------------------
badge_text = lang["badge_ready"] if is_ready else lang["badge_setup"]
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-title">🤖 {APP_NAME}</div>
        <p class="hero-subtitle">{lang["subtitle"]}</p>
        <span class="status-badge">{badge_text}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if not is_ready:
    st.info(
        "**One-time setup:** Add your free `GROQ_API_KEY` (from https://console.groq.com/keys) "
        "in **Streamlit Cloud → App Settings → Secrets** like this:\n\n"
        "```toml\nGROQ_API_KEY = \"your_groq_api_key_here\"\n```"
    )


# ---------------------------------------------------------------------------
# 8. Welcome screen with clickable starter prompts
# ---------------------------------------------------------------------------
if not st.session_state.messages and not st.session_state.pending_prompt:
    st.markdown(lang["try_asking"])
    cols = st.columns(len(lang["example_prompts"]))
    for col, suggestion in zip(cols, lang["example_prompts"]):
        if col.button(suggestion, use_container_width=True):
            st.session_state.pending_prompt = suggestion
            st.rerun()


# ---------------------------------------------------------------------------
# 9. Display previous conversation messages
# ---------------------------------------------------------------------------
for message in st.session_state.messages:
    avatar = "🧑" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message.get("audio"):
            st.audio(message["audio"], format="audio/mp3", autoplay=False)


# ---------------------------------------------------------------------------
# 10. Voice recorder + Text input box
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
                    st.error(format_api_error(error))
                else:
                    if transcript:
                        voice_prompt = transcript
                    else:
                        st.warning(lang["no_speech"])

typed_prompt = st.chat_input(lang["input_placeholder"])

if typed_prompt:
    user_prompt = typed_prompt.strip()
elif voice_prompt:
    user_prompt = voice_prompt
elif st.session_state.pending_prompt:
    user_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
else:
    user_prompt = None


# ---------------------------------------------------------------------------
# 11. Generate AI reply & optional voice audio
# ---------------------------------------------------------------------------
if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_prompt)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner(lang["thinking"]):
            try:
                client = create_groq_client(api_key)
                ai_reply = ask_groq(
                    client,
                    st.session_state.messages,
                    language_code=selected_lang,
                )
            except Exception as error:
                st.error(format_api_error(error))
            else:
                st.markdown(ai_reply)

                audio_reply = None
                if speak_replies:
                    with st.spinner(lang["generating_voice"]):
                        audio_reply, tts_error = text_to_speech(
                            ai_reply,
                            language_code=selected_lang,
                        )
                    if audio_reply:
                        st.audio(audio_reply, format="audio/mp3", autoplay=True)
                    elif tts_error:
                        st.caption(f"ℹ️ {tts_error}")

                message_entry = {"role": "assistant", "content": ai_reply}
                if audio_reply:
                    message_entry["audio"] = audio_reply
                st.session_state.messages.append(message_entry)

    message_count_placeholder.markdown(
        f"**Messages in chat:** `{len(st.session_state.messages)}`"
    )
