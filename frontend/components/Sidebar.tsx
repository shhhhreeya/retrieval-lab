"use client";

import { useRef, useState } from "react";
import type { DocInfo, Project } from "@/lib/api";

type Props = {
  projects: Project[];
  project: string | null;
  onSelectProject: (name: string) => void;
  onCreateProject: (name: string) => void;
  docs: DocInfo[];
  uploading: string | null;
  onUpload: (files: File[]) => void;
  onInspect: (doc: DocInfo) => void;
  onDelete: (doc: DocInfo) => void;
  rerank: boolean;
  onRerank: (v: boolean) => void;
};

export default function Sidebar(p: Props) {
  const [newName, setNewName] = useState("");
  const fileRef = useRef<HTMLInputElement>(null);

  return (
    <aside className="flex h-full flex-col border-r border-slate-200 bg-white">
      <div className="border-b border-slate-200 p-4">
        <h1 className="text-lg font-semibold">RAG Notes</h1>
        <p className="text-xs text-slate-500">Chat with your PDFs, with page citations</p>
      </div>

      <div className="space-y-2 border-b border-slate-200 p-4">
        <label className="text-xs font-medium uppercase tracking-wide text-slate-500">Project</label>
        <select
          className="w-full rounded-md border border-slate-300 bg-white px-2 py-1.5 text-sm"
          value={p.project ?? ""}
          onChange={(e) => p.onSelectProject(e.target.value)}
        >
          {p.projects.length === 0 && <option value="">No projects yet</option>}
          {p.projects.map((pr) => (
            <option key={pr.name} value={pr.name}>
              {pr.name} ({pr.documents})
            </option>
          ))}
        </select>
        <form
          className="flex gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            if (newName.trim()) {
              p.onCreateProject(newName.trim());
              setNewName("");
            }
          }}
        >
          <input
            className="min-w-0 flex-1 rounded-md border border-slate-300 px-2 py-1.5 text-sm"
            placeholder="New project name"
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
          />
          <button className="rounded-md bg-slate-900 px-3 py-1.5 text-sm text-white hover:bg-slate-700">Add</button>
        </form>
      </div>

      <div className="flex-1 space-y-2 overflow-y-auto p-4">
        <div className="flex items-center justify-between">
          <label className="text-xs font-medium uppercase tracking-wide text-slate-500">Sources</label>
          <button
            disabled={!p.project || !!p.uploading}
            onClick={() => fileRef.current?.click()}
            className="rounded-md border border-slate-300 px-2 py-1 text-xs hover:bg-slate-100 disabled:opacity-40"
          >
            + Upload PDF
          </button>
          <input
            ref={fileRef}
            type="file"
            accept="application/pdf"
            multiple
            hidden
            onChange={(e) => {
              if (e.target.files?.length) p.onUpload(Array.from(e.target.files));
              e.target.value = "";
            }}
          />
        </div>

        {p.uploading && (
          <div className="rounded-md bg-amber-50 p-2 text-xs text-amber-800">Indexing {p.uploading}… (parsing, chunking, embedding)</div>
        )}
        {p.docs.length === 0 && !p.uploading && (
          <p className="text-sm text-slate-400">No documents yet. Upload a PDF to start.</p>
        )}
        {p.docs.map((d) => (
          <div key={d.doc_id} className="rounded-lg border border-slate-200 p-2.5">
            <div className="truncate text-sm font-medium" title={d.filename}>{d.filename}</div>
            <div className="mt-0.5 text-xs text-slate-500">
              {d.pages} pages · {d.chunks} chunks · {d.tables} tables · {d.images} images
            </div>
            <div className="mt-2 flex gap-2">
              <button onClick={() => p.onInspect(d)} className="rounded border border-slate-300 px-2 py-0.5 text-xs hover:bg-slate-100">
                Inspect chunks
              </button>
              <button onClick={() => p.onDelete(d)} className="rounded border border-red-200 px-2 py-0.5 text-xs text-red-600 hover:bg-red-50">
                Delete
              </button>
            </div>
          </div>
        ))}
      </div>

      <label className="flex cursor-pointer items-start gap-2 border-t border-slate-200 p-4 text-xs text-slate-600">
        <input type="checkbox" className="mt-0.5" checked={p.rerank} onChange={(e) => p.onRerank(e.target.checked)} />
        <span>
          <span className="font-medium">Use reranker</span> (slower; in my evals it helps dense search but not hybrid + chunk headers)
        </span>
      </label>
    </aside>
  );
}
