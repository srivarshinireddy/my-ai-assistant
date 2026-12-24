# My AI Assistant — 24/7 Cloud Edition 🤖🎤

A **permanent, 24/7 online** version of **My AI Assistant** hosted for **free** on **Streamlit Community Cloud**!

Works on **PC and Mobile** (including **microphone + natural English & తెలుగు voice**) **even when your laptop is turned OFF**.

## Project Structure

```text
my-ai-chatbot-cloud/
    app.py            # Streamlit UI + Groq Llama 3.3 + Whisper + edge-tts
    requirements.txt  # Lightweight cloud dependencies
    README.md         # Free 24/7 deployment guide
```

## Deploy Free in 4 Simple Steps (No Credit Card Needed!)

### 1. Get a Free Groq API Key
1. Go to **https://console.groq.com/keys** and sign in (Google/GitHub works!).
2. Click **Create API Key**, give it a name like `my-ai-assistant`, and copy the key.
3. **Important:** Never upload or paste this key into GitHub or public chats!

### 2. Upload the 3 Files to GitHub
1. Go to **https://github.com/new** (create a free GitHub account if needed).
2. Name the repository `my-ai-assistant` and set it to **Public** (free Streamlit Cloud supports public repos easily).
3. Click **Create repository**.
4. Click **uploading an existing file**, drag in these 3 files from `my-ai-chatbot-cloud/`:
   - `app.py`
   - `requirements.txt`
   - `README.md`
5. Click **Commit changes**.

### 3. Deploy Free on Streamlit Community Cloud
1. Go to **https://share.streamlit.io** and sign in with **GitHub**.
2. Click **Create app** (or **New app**).
3. Select:
   - **Repository:** `your-username/my-ai-assistant`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Advanced settings...** → in the **Secrets** box, paste:
   ```toml
   GROQ_API_KEY = "paste_your_groq_key_here"
   ```
5. Click **Deploy!**

### 4. Share Your Permanent 24/7 Link!
Wait ~1–2 minutes. You'll get a permanent HTTPS link like:
```text
https://my-ai-assistant.streamlit.app
```
- Works **24/7** — even when your laptop is OFF!
- Works on **PC and Mobile** (including **mic button** because it is `https://`!).
- Supports **English & తెలుగు (Telugu)** text and voice!
- Each friend gets their **own private chat**!
- No ngrok, no Cloudflare Tunnel, and no `start_chatbot.bat` needed!

> **Keep your local Ollama version too!** Your original 100% offline version is still untouched in `my-ai-chatbot/`.
