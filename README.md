# ClipFinder AI

Upload a video, search for **anything** in natural language, and jump to the matching timestamps.

Example searches: `when the car enters`, `person in blue shirt`, `door opens`, `dog runs`.

## Stack

- **Frontend:** React + Vite + TypeScript
- **Backend:** FastAPI (Python)
- **Video:** FFmpeg frame extraction
- **AI (default):** Local CLIP (`clip-ViT-B-32`) — free, offline after first download
- **AI (optional):** OpenAI GPT-4o-mini or Google Gemini

## Prerequisites

- Python 3.11+
- Node.js 18+
- [FFmpeg](https://ffmpeg.org/) on your PATH (`ffmpeg` and `ffprobe`)
- ~2GB+ free RAM for local CLIP
- Internet once (first run downloads the CLIP model ~350MB)

## Setup

### 1. Backend

```bash
cd backend
python -m venv .venv

# Windows
.\.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env
```

**Windows CPU tip:** if `torch` install is slow or fails, install the CPU wheel first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Default `.env` uses free local AI — no API keys needed:

```env
AI_PROVIDER=local
LOCAL_CLIP_MODEL=clip-ViT-B-32
LOCAL_MATCH_THRESHOLD=0.22
LOCAL_TOP_K=8
```

Start the API:

```bash
python run.py
```

API runs at [http://127.0.0.1:8000](http://127.0.0.1:8000)  
Docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173)

## How it works (local)

1. You upload a video
2. FFmpeg extracts frames every ~1.5 seconds
3. Local CLIP embeds each frame and caches `embeddings.npy`
4. Your text query is embedded with the same model
5. Cosine similarity ranks frames; timestamps above the threshold are returned
6. Click a result to seek the player to that moment

First upload/search may take longer while CLIP downloads and loads. Later searches are much faster.

## Optional cloud providers

```env
AI_PROVIDER=openai   # or gemini | auto
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...
```

`auto` uses OpenAI/Gemini if a key is set, otherwise falls back to local CLIP.

## Project layout

```
clipfinder-ai/
  backend/
    app/
      main.py              # API routes
      config.py
      services/
        video.py           # upload, probe, frame extraction
        local_clip.py      # free local CLIP embeddings + search
        search.py          # provider routing (local / openai / gemini)
    uploads/               # stored videos
    data/frames/           # frames + embeddings.npy
    requirements.txt
    .env.example
    run.py
  frontend/
    src/
      App.tsx
      api.ts
      index.css
```

## Tips

- Shorter videos process faster on CPU
- More specific queries usually score better (`red sedan` vs `car`)
- Lower `LOCAL_MATCH_THRESHOLD` (e.g. `0.18`) for more results; raise it (e.g. `0.28`) for stricter matches
- Adjust `FRAME_INTERVAL_SECONDS` for speed vs coverage

## License

MIT
