import { useCallback, useEffect, useRef, useState } from "react";
import {
  deleteVideo,
  getHealth,
  getVideo,
  listVideos,
  searchVideo,
  uploadVideo,
  videoStreamUrl,
  type HealthResponse,
  type MatchResult,
  type SearchResponse,
  type VideoRecord,
} from "./api";

const EXAMPLE_QUERIES = [
  "when the car enters",
  "person walking",
  "someone opens a door",
  "red object",
  "people talking",
];

/** How long to play each clicked moment before pausing for review */
const MOMENT_PREVIEW_SECONDS = 4;

function formatDuration(seconds: number): string {
  if (!seconds || Number.isNaN(seconds)) return "—";
  const total = Math.round(seconds);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const videoShellRef = useRef<HTMLDivElement>(null);
  const previewEndRef = useRef<number | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [videos, setVideos] = useState<VideoRecord[]>([]);
  const [active, setActive] = useState<VideoRecord | null>(null);
  const [query, setQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [activeMatch, setActiveMatch] = useState<number | null>(null);
  const [playingMoment, setPlayingMoment] = useState(false);

  const refreshVideos = useCallback(async () => {
    const items = await listVideos();
    setVideos(items);
    return items;
  }, []);

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() =>
        setHealth({
          status: "down",
          ai_provider: "unknown",
          openai_configured: false,
          gemini_configured: false,
          ready_for_search: false,
        }),
      );
    refreshVideos().catch((err) => setError(err.message));
  }, [refreshVideos]);

  // Pause when the short moment preview window ends
  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;

    const onTimeUpdate = () => {
      const end = previewEndRef.current;
      if (end == null) return;
      if (el.currentTime >= end) {
        el.pause();
        previewEndRef.current = null;
        setPlayingMoment(false);
      }
    };

    const onPause = () => {
      if (previewEndRef.current != null && el.currentTime >= (previewEndRef.current - 0.05)) {
        setPlayingMoment(false);
      }
    };

    el.addEventListener("timeupdate", onTimeUpdate);
    el.addEventListener("pause", onPause);
    return () => {
      el.removeEventListener("timeupdate", onTimeUpdate);
      el.removeEventListener("pause", onPause);
    };
  }, [active?.id]);

  // Poll while processing
  useEffect(() => {
    if (!active || active.status !== "processing") return;

    const timer = setInterval(async () => {
      try {
        const updated = await getVideo(active.id);
        setActive(updated);
        setVideos((prev) => prev.map((v) => (v.id === updated.id ? updated : v)));
        if (updated.status !== "processing") {
          clearInterval(timer);
        }
      } catch {
        /* ignore transient poll errors */
      }
    }, 1500);

    return () => clearInterval(timer);
  }, [active]);

  async function handleFile(file: File | null | undefined) {
    if (!file) return;
    setError(null);
    setResult(null);
    setActiveMatch(null);
    setPlayingMoment(false);
    previewEndRef.current = null;
    setUploading(true);
    try {
      const uploaded = await uploadVideo(file);
      const record = await getVideo(uploaded.id);
      setActive(record);
      await refreshVideos();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  }

  async function onSearch(e?: React.FormEvent) {
    e?.preventDefault();
    if (!active || !query.trim()) return;
    setSearching(true);
    setError(null);
    setActiveMatch(null);
    setPlayingMoment(false);
    previewEndRef.current = null;
    try {
      const data = await searchVideo(active.id, query.trim());
      setResult(data);
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : "Search failed");
    } finally {
      setSearching(false);
    }
  }

  function jumpTo(match: MatchResult, index: number) {
    setActiveMatch(index);
    const el = videoRef.current;
    if (!el) return;

    const start = Math.max(0, match.timestamp);
    const videoDuration = Number.isFinite(el.duration) && el.duration > 0 ? el.duration : start + MOMENT_PREVIEW_SECONDS;
    const rangeEnd =
      match.timestamp_end != null && match.timestamp_end > start
        ? match.timestamp_end
        : start + MOMENT_PREVIEW_SECONDS;
    previewEndRef.current = Math.min(Math.max(rangeEnd, start + 1), videoDuration);
    setPlayingMoment(true);

    videoShellRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });

    const playFromSeek = () => {
      void el.play().catch(() => {
        setPlayingMoment(false);
        previewEndRef.current = null;
      });
    };

    const onSeeked = () => {
      el.removeEventListener("seeked", onSeeked);
      playFromSeek();
    };

    el.addEventListener("seeked", onSeeked);
    el.currentTime = start;

    // If already at this time, seeked may not fire
    if (Math.abs(el.currentTime - start) < 0.05) {
      el.removeEventListener("seeked", onSeeked);
      playFromSeek();
    }
  }

  async function selectVideo(id: string) {
    setError(null);
    setResult(null);
    setActiveMatch(null);
    setPlayingMoment(false);
    previewEndRef.current = null;
    setQuery("");
    try {
      const record = await getVideo(id);
      setActive(record);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load video");
    }
  }

  async function removeVideo(id: string) {
    try {
      await deleteVideo(id);
      if (active?.id === id) {
        setActive(null);
        setResult(null);
        setActiveMatch(null);
        setPlayingMoment(false);
        previewEndRef.current = null;
      }
      await refreshVideos();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    }
  }

  const apiReady = health?.status === "ok";
  const searchReady = Boolean(health?.ready_for_search);
  const canSearch = active?.status === "ready" && !searching && query.trim().length > 0;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden>
            <svg viewBox="0 0 24 24" fill="none">
              <path d="M5 17V7l9 5-9 5Z" fill="#7CFFB2" />
              <circle cx="17" cy="9" r="3.2" stroke="#7CFFB2" strokeWidth="1.8" />
              <path d="M19.2 11.2L21 13" stroke="#7CFFB2" strokeWidth="1.8" strokeLinecap="round" />
            </svg>
          </div>
          <div>
            <h1>ClipFinder AI</h1>
            <p>Find any clip in your video with AI</p>
          </div>
        </div>
        <div className="status-pill">
          <span className={`status-dot ${apiReady && searchReady ? "ok" : ""}`} />
          {apiReady
            ? searchReady
              ? health?.resolved_provider === "local" || health?.ai_provider === "local"
                ? "Local AI ready"
                : health?.resolved_provider === "llama" || health?.ai_provider === "llama"
                  ? "Local Llama AI ready"
                  : "AI ready"
              : "API up · configure AI"
            : "Backend offline"}
        </div>
      </header>

      <section className="hero">
        <h2>Search your video like a memory.</h2>
        <p>
          Upload a clip, ask anything in plain language, and jump straight to the
          matching timestamps.
        </p>
      </section>

      <div className="workspace">
        <section className="panel panel-pad">
          <div
            className={`dropzone ${dragOver ? "active" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              void handleFile(e.dataTransfer.files?.[0]);
            }}
          >
            <input
              type="file"
              accept="video/mp4,video/webm,video/quicktime,video/x-msvideo,.mp4,.mov,.avi,.mkv,.webm,.m4v"
              disabled={uploading}
              onChange={(e) => void handleFile(e.target.files?.[0])}
            />
            <h3>{uploading ? "Uploading…" : "Drop a video here"}</h3>
            <p>MP4, MOV, WEBM, MKV · then search any action, object, or scene</p>
          </div>

          {active && (
            <>
              <div
                className={`video-shell ${playingMoment ? "playing-moment" : ""}`}
                ref={videoShellRef}
              >
                <video
                  ref={videoRef}
                  key={active.id}
                  src={videoStreamUrl(active.id)}
                  controls
                  preload="metadata"
                />
                {playingMoment && activeMatch != null && result?.matches[activeMatch] && (
                  <div className="now-playing-banner">
                    Playing moment {result.matches[activeMatch].timestamp_label}
                  </div>
                )}
              </div>
              <div className="meta-row">
                <span className="chip">{active.original_name}</span>
                <span className={`chip ${active.status}`}>{active.status}</span>
                <span className="chip">{formatDuration(active.duration)}</span>
                {active.frame_count > 0 && (
                  <span className="chip">{active.frame_count} frames</span>
                )}
              </div>
              {active.status === "failed" && active.error && (
                <p className="error" style={{ marginTop: "0.85rem" }}>
                  {active.error}
                </p>
              )}
              {active.status === "processing" && (
                <p className="message" style={{ marginTop: "0.85rem" }}>
                  {active.caption_total
                    ? `Captioning moments with local LLM: ${active.caption_done} / ${active.caption_total}…`
                    : active.frame_count > 0
                      ? "Frames extracted, embedding for search…"
                      : "Extracting frames so the model can search moments…"}
                </p>
              )}
            </>
          )}

          {videos.length > 0 && (
            <div className="library">
              <h3>Your uploads</h3>
              <div className="library-list">
                {videos.map((v) => (
                  <div key={v.id} className={`library-item ${active?.id === v.id ? "active" : ""}`}>
                    <button
                      type="button"
                      className="btn-ghost"
                      style={{ flex: 1, textAlign: "left", border: "none", background: "transparent", padding: 0 }}
                      onClick={() => void selectVideo(v.id)}
                    >
                      <div className="name">{v.original_name}</div>
                      <div className="sub">
                        {v.status} · {formatDuration(v.duration)}
                      </div>
                    </button>
                    <button type="button" className="btn-ghost" onClick={() => void removeVideo(v.id)}>
                      Remove
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>

        <section className="panel panel-pad">
          <form className="search-box" onSubmit={(e) => void onSearch(e)}>
            <label htmlFor="query">What do you want to find?</label>
            <div className="search-row">
              <input
                id="query"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder='e.g. "when the car enters"'
                disabled={!active || active.status !== "ready" || searching}
              />
              <button className="btn btn-primary" type="submit" disabled={!canSearch}>
                {searching ? (
                  <>
                    <span className="spinner" />
                    Searching
                  </>
                ) : (
                  "Search"
                )}
              </button>
            </div>
            <div className="hints">
              {EXAMPLE_QUERIES.map((hint) => (
                <button
                  key={hint}
                  type="button"
                  className="hint"
                  disabled={!active || active.status !== "ready" || searching}
                  onClick={() => setQuery(hint)}
                >
                  {hint}
                </button>
              ))}
            </div>
          </form>

          {!searchReady && apiReady && (
            <p className="message" style={{ marginTop: "1rem" }}>
              Set <code>AI_PROVIDER=llama</code> in <code>backend/.env</code> for free
              on-device search with a local Llama vision model (via Ollama), or add a
              cloud API key.
            </p>
          )}

          {error && (
            <p className="error" style={{ marginTop: "1rem" }}>
              {error}
            </p>
          )}

          <div className="results">
            {!result && !error && (
              <div className="empty">
                {active?.status === "ready"
                  ? "Ask anything present in the video. Matching times will appear here."
                  : "Upload a video to start searching moments."}
              </div>
            )}

            {result && (
              <>
                <div className="results-head">
                  <h3>
                    {result.matches.length
                      ? `${result.matches.length} match${result.matches.length === 1 ? "" : "es"}`
                      : "No matches"}
                  </h3>
                  <span>
                    {result.frames_analyzed} frames · {result.provider}
                  </span>
                </div>
                {result.matches.length > 0 && (
                  <p className="message">
                    Click a moment to jump there and play a short preview.
                  </p>
                )}
                {result.summary && <p className="message">{result.summary}</p>}
                {result.matches.map((match, index) => {
                  const isActive = activeMatch === index;
                  const isPlaying = isActive && playingMoment;
                  return (
                    <button
                      key={`${match.timestamp}-${index}`}
                      type="button"
                      className={`match ${isActive ? "active" : ""} ${isPlaying ? "playing" : ""}`}
                      style={{ animationDelay: `${index * 0.05}s` }}
                      onClick={() => jumpTo(match, index)}
                    >
                      <div className="match-top">
                        <time>{match.timestamp_label}</time>
                        <span className="confidence">
                          {isPlaying
                            ? "Playing now"
                            : isActive
                              ? "Selected"
                              : `${Math.round(match.confidence * 100)}% confidence`}
                        </span>
                      </div>
                      <strong>{match.label}</strong>
                      {match.reason && <p>{match.reason}</p>}
                      {match.source === "llm_caption" && (
                        <span className="chip" style={{ marginTop: "0.4rem" }}>
                          local LLM caption
                        </span>
                      )}
                      <span className="match-action">
                        {isPlaying ? "Watching this moment…" : "Click to play from here"}
                      </span>
                    </button>
                  );
                })}
              </>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}