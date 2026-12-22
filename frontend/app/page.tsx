"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ChatPanel, { type Message } from "@/components/ChatPanel";
import InspectorModal from "@/components/InspectorModal";
import Sidebar from "@/components/Sidebar";
import SourcesPanel from "@/components/SourcesPanel";
import {
  chatStream, createProject, deleteDoc, listDocs, listProjects, uploadDoc,
  type DocInfo, type Project,
} from "@/lib/api";

let counter = 0;
const uid = () => `m${Date.now()}-${counter++}`;

export default function Home() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [project, setProject] = useState<string | null>(null);
  const [docs, setDocs] = useState<DocInfo[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [rerank, setRerank] = useState(false);
  const [inspect, setInspect] = useState<DocInfo | null>(null);
  const [activeMsg, setActiveMsg] = useState<string | null>(null);
  const [activeSource, setActiveSource] = useState(1);
  const abort = useRef<AbortController | null>(null);

  const fail = (e: unknown) => setError(e instanceof Error ? e.message : String(e));

  const refreshProjects = useCallback(async () => {
    const list = await listProjects();
    setProjects(list);
    return list;
  }, []);

  useEffect(() => {
    refreshProjects()
      .then((list) => setProject((cur) => cur ?? list[0]?.name ?? null))
      .catch((e) => setError(`Backend se connect nahi ho paya (${e.message}). uvicorn chal raha hai?`));
  }, [refreshProjects]);

  useEffect(() => {
    setMessages([]);
    setActiveMsg(null);
    if (!project) return setDocs([]);
    listDocs(project).then(setDocs).catch(fail);
  }, [project]);

  const activeSources = useMemo(
    () => messages.find((m) => m.id === activeMsg)?.sources ?? null,
    [messages, activeMsg],
  );

  const onCreateProject = async (name: string) => {
    try {
      const p = await createProject(name);
      await refreshProjects();
      setProject(p.name);
      setError(null);
    } catch (e) { fail(e); }
  };

  const onUpload = async (files: File[]) => {
    if (!project) return;
    setError(null);
    for (const f of files) {
      setUploading(f.name);
      try {
        await uploadDoc(project, f);
        setDocs(await listDocs(project));
      } catch (e) { fail(e); }
    }
    setUploading(null);
    refreshProjects().catch(fail);
  };

  const onDelete = async (d: DocInfo) => {
    if (!project || !window.confirm(`Delete ${d.filename}?`)) return;
    try {
      await deleteDoc(project, d.doc_id);
      setDocs(await listDocs(project));
      refreshProjects().catch(fail);
    } catch (e) { fail(e); }
  };

  const onSend = async (question: string) => {
    if (!project) return;
    setError(null);
    const aId = uid();
    setMessages((ms) => [
      ...ms,
      { id: uid(), role: "user", content: question },
      { id: aId, role: "assistant", content: "", streaming: true },
    ]);
    const patch = (fn: (m: Message) => Message) => setMessages((ms) => ms.map((m) => (m.id === aId ? fn(m) : m)));
    const ctrl = new AbortController();
    abort.current = ctrl;
    setBusy(true);
    try {
      for await (const ev of chatStream(project, question, rerank, ctrl.signal)) {
        if (ev.type === "sources") {
          patch((m) => ({ ...m, sources: ev.sources }));
          setActiveMsg(aId);
          setActiveSource(1);
        } else if (ev.type === "token") {
          patch((m) => ({ ...m, content: m.content + ev.text }));
        } else if (ev.type === "error") {
          patch((m) => ({ ...m, error: ev.message }));
        }
      }
    } catch (e) {
      if ((e as Error).name !== "AbortError") patch((m) => ({ ...m, error: (e as Error).message }));
    } finally {
      patch((m) => ({ ...m, streaming: false }));
      setBusy(false);
      abort.current = null;
    }
  };

  const onRetry = (aId: string) => {
    const i = messages.findIndex((m) => m.id === aId);
    const user = messages[i - 1];
    if (i < 1 || user?.role !== "user") return;
    setMessages((ms) => ms.filter((m) => m.id !== aId && m.id !== user.id));
    onSend(user.content);
  };

  const disabledReason = !project
    ? "Create a project first."
    : docs.length === 0
      ? "Upload a PDF to start chatting."
      : null;

  return (
    <div className="grid h-screen grid-cols-[280px_minmax(0,1fr)_440px]">
      <Sidebar
        projects={projects}
        project={project}
        onSelectProject={setProject}
        onCreateProject={onCreateProject}
        docs={docs}
        uploading={uploading}
        onUpload={onUpload}
        onInspect={setInspect}
        onDelete={onDelete}
        rerank={rerank}
        onRerank={setRerank}
      />
      <div className="relative min-w-0">
        {error && (
          <div className="absolute inset-x-4 top-3 z-10 flex items-start justify-between gap-3 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
            <span>{error}</span>
            <button onClick={() => setError(null)} className="text-red-400 hover:text-red-700">✕</button>
          </div>
        )}
        <ChatPanel
          messages={messages}
          busy={busy}
          disabledReason={disabledReason}
          onSend={onSend}
          onStop={() => abort.current?.abort()}
          onRetry={onRetry}
          onCite={(id, n) => {
            setActiveMsg(id);
            setActiveSource(n);
          }}
        />
      </div>
      <SourcesPanel sources={activeSources} active={activeSource} onActive={setActiveSource} />
      {inspect && project && <InspectorModal project={project} doc={inspect} onClose={() => setInspect(null)} />}
    </div>
  );
}
