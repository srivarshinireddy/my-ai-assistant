# My AI Assistant — All-in-One 24/7 Cloud Edition 🤖🎤

A **permanent, 24/7 online** English & తెలుగు AI chatbot hosted free on **Render** (and compatible with Streamlit Community Cloud).

## Features
- **5 Chat Modes:** General Assistant, Study Tutor, Coding Helper, English Grammar Coach, Telugu Translator
- **Auto-Detect Language:** English, తెలుగు (Telugu), and Tenglish/Hinglish
- **Live Streaming Replies:** Word-by-word responses powered by Groq `openai/gpt-oss-120b`
- **Voice Input & Output:** Groq `whisper-large-v3-turbo` mic input + natural `edge-tts` voices with Male/Female picker (`Neerja`, `Prabhat`, `Aria`, `Shruti`, `Mohan`)
- **Upload & Chat with PDFs / Documents:** `.pdf`, `.txt`, and `.md` via `pypdf`
- **Image Understanding:** Upload photos (`.png`, `.jpg`, `.jpeg`, `.webp`) and ask questions (auto-detects active Groq vision model)
- **Multiple Saved Chats:** Create, switch, and delete chat threads inside your session
- **Copy, Regenerate & Download:** One-tap copy popover, regenerate answer, and export chat as `.md`
- **Daily Fun Fact & Prompt of the Day**
- **Smart Error Handling & Retry Button**
- **Clean Mobile & Desktop UI**

## Environment Variable Required
Set `GROQ_API_KEY` (from https://console.groq.com/keys) in:
- **Render:** Service → **Environment** → `GROQ_API_KEY` (no quotes)
- **Streamlit Cloud:** App → **Settings** → **Secrets** (`GROQ_API_KEY = "your_key"`)

Never commit your API key to GitHub!

## Run Locally (Optional)
```powershell
pip install -r requirements.txt
set GROQ_API_KEY=your_key_here
streamlit run app.py
```
