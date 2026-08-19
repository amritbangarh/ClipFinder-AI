import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# The local CLIP model is already downloaded and cached; skip huggingface_hub's
# online "check for updates" call so a flaky connection doesn't add multi-second
# retry delays (ConnectionResetError + backoff) to every model load.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
DATA_DIR = BASE_DIR / "data"
FRAMES_DIR = DATA_DIR / "frames"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    google_api_key: str = ""
    groq_api_key: str = ""
    ai_provider: str = "local"
    frame_interval_seconds: float = 1.5
    max_frames_per_search: int = 40
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    local_clip_model: str = "clip-ViT-B-32"
    local_match_threshold: float = 0.22
    local_top_k: int = 8

    # Scene-based chunking (partitions video by real cuts instead of a fixed clock)
    enable_scene_chunking: bool = True
    scene_threshold: float = 0.35
    min_chunk_seconds: float = 1.0
    max_chunk_seconds: float = 6.0

    # Optional local-LLM captioning + embedding layer (Ollama), opt-in
    enable_local_llm_chunks: bool = False
    ollama_base_url: str = "http://localhost:11434"
    ollama_vision_model: str = "llava"
    ollama_text_embed_model: str = "nomic-embed-text"
    local_llm_match_threshold: float = 0.55
    local_llm_top_k: int = 8

    # AI_PROVIDER=llama: fast local CLIP similarity picks the top llama_max_frames
    # candidates first (no LLM call), then captions just those with a vision model
    # via Ollama (ollama_vision_model above, default "llava" — the slow step,
    # ~10-20s/frame on CPU, hence keeping this count low), then reasons over the
    # captions with a real Llama TEXT model to pick matching moments. Uses hosted
    # Llama 3.3 70B on Groq when GROQ_API_KEY is set (fast, free tier); otherwise
    # falls back to a local Llama text model through Ollama's OpenAI-compatible API.
    groq_llama_model: str = "llama-3.3-70b-versatile"
    local_llama_text_model: str = "llama3.2"
    llama_max_frames: int = 6


settings = Settings()

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_DIR.mkdir(parents=True, exist_ok=True)