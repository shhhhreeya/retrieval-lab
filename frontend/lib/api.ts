import { parseSSE } from "./sse";

export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Project = { name: string; documents: number };
export type DocInfo = {
  doc_id: string; filename: string; pages: number; text_pages: number;
  images: number; tables: number; chunks: number; strategy: string;
};
export type ChunkInfo = {
  id: string; page: number; text: string; chars: number; has_table: boolean; page_image: string | null;
};
export type Source = {
  n: number; filename: string; page: number; text: string; score: number;
  page_image: string | null; images: string[]; has_table: boolean;
};
export type ChatEvent =
  | { type: "sources"; sources: Source[] }
  | { type: "token"; text: string }
  | { type: "done" }
  | { type: "error"; message: string };

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const body = await res.json();
      msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch { /* body JSON nahi tha */ }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

const enc = encodeURIComponent;

export const listProjects = () => fetch(`${API}/projects`).then((r) => json<Project[]>(r));
export const createProject = (name: string) =>
  fetch(`${API}/projects`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name }),
  }).then((r) => json<Project>(r));
export const listDocs = (p: string) => fetch(`${API}/projects/${enc(p)}/documents`).then((r) => json<DocInfo[]>(r));
export const uploadDoc = (p: string, file: File) => {
  const fd = new FormData();
  fd.append("file", file);
  return fetch(`${API}/projects/${enc(p)}/documents`, { method: "POST", body: fd }).then((r) => json<DocInfo>(r));
};
export const listChunks = (p: string, docId: string) =>
  fetch(`${API}/projects/${enc(p)}/documents/${enc(docId)}/chunks`).then((r) => json<ChunkInfo[]>(r));
export const deleteDoc = (p: string, docId: string) =>
  fetch(`${API}/projects/${enc(p)}/documents/${enc(docId)}`, { method: "DELETE" }).then((r) => json<{ deleted: string }>(r));

export async function* chatStream(
  project: string, question: string, rerank: boolean, signal?: AbortSignal,
): AsyncGenerator<ChatEvent> {
  const res = await fetch(`${API}/projects/${enc(project)}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, mode: rerank ? "hybrid_rerank" : "hybrid", k: 5 }),
    signal,
  });
  if (!res.ok || !res.body) {
    await json(res); // error throw karega
    return;
  }
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const { events, rest } = parseSSE<ChatEvent>(buf);
    buf = rest;
    for (const e of events) yield e;
  }
}

export const assetUrl = (path: string | null) => (path ? `${API}${path}` : null);
