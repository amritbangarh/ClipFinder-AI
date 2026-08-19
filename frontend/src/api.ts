export type VideoStatus = "processing" | "ready" | "failed";

export interface VideoRecord {
  id: string;
  filename: string;
  original_name: string;
  duration: number;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  created_at: string;
  status: VideoStatus;
  error?: string | null;
  caption_done?: number;
  caption_total?: number;
}

export interface MatchResult {
  timestamp: number;
  timestamp_end?: number;
  timestamp_label: string;
  confidence: number;
  label: string;
  reason: string;
  source?: "clip_frame" | "llm_caption" | string;
}

export interface SearchResponse {
  matches: MatchResult[];
  summary: string;
  provider: string;
  frames_analyzed: number;
  query: string;
}

export interface HealthResponse {
  status: string;
  ai_provider: string;
  resolved_provider?: string;
  openai_configured: boolean;
  gemini_configured: boolean;
  local_ready?: boolean;
  local_loaded?: boolean;
  local_model?: string;
  local_error?: string | null;
  scene_chunking_enabled?: boolean;
  ollama_enabled?: boolean;
  ollama_reachable?: boolean;
  llama_vision_model?: string;
  ready_for_search: boolean;
}

const API_BASE = "";

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data.detail === "string") return data.detail;
    return JSON.stringify(data.detail ?? data);
  } catch {
    return res.statusText || "Request failed";
  }
}

export async function getHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function listVideos(): Promise<VideoRecord[]> {
  const res = await fetch(`${API_BASE}/api/videos`);
  if (!res.ok) throw new Error(await parseError(res));
  const data = await res.json();
  return data.videos;
}

export async function getVideo(id: string): Promise<VideoRecord> {
  const res = await fetch(`${API_BASE}/api/videos/${id}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function uploadVideo(file: File): Promise<{ id: string; status: string }> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/api/videos`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function searchVideo(id: string, query: string): Promise<SearchResponse> {
  const res = await fetch(`${API_BASE}/api/videos/${id}/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export function videoStreamUrl(id: string): string {
  return `${API_BASE}/api/videos/${id}/file`;
}

export async function deleteVideo(id: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/videos/${id}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await parseError(res));
}