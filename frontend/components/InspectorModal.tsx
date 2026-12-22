"use client";

import { useEffect, useState } from "react";
import { listChunks, type ChunkInfo, type DocInfo } from "@/lib/api";

export default function InspectorModal({ project, doc, onClose }: { project: string; doc: DocInfo; onClose: () => void }) {
  const [chunks, setChunks] = useState<ChunkInfo[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [open, setOpen] = useState<string | null>(null);

  useEffect(() => {
    listChunks(project, doc.doc_id).then(setChunks).catch((e: Error) => setErr(e.message));
  }, [project, doc.doc_id]);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-6" onClick={onClose}>
      <div className="flex max-h-full w-full max-w-3xl flex-col rounded-xl bg-white shadow-xl" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-start justify-between border-b border-slate-200 p-4">
          <div>
            <h3 className="font-semibold">{doc.filename}</h3>
            <p className="text-xs text-slate-500">
              Ingestion pipeline: {doc.pages} pages → {doc.text_pages} with text · {doc.tables} tables · {doc.images} images →{" "}
              {doc.chunks} chunks ({doc.strategy})
            </p>
          </div>
          <button onClick={onClose} className="rounded px-2 text-slate-500 hover:bg-slate-100">✕</button>
        </div>
        <div className="flex-1 space-y-2 overflow-y-auto p-4">
          {err && <p className="text-sm text-red-600">{err}</p>}
          {!chunks && !err && <p className="text-sm text-slate-400">Loading chunks…</p>}
          {chunks?.map((c) => (
            <div key={c.id} className="rounded-lg border border-slate-200 p-3">
              <div className="mb-1 flex items-center gap-2 text-xs text-slate-500">
                <span className="rounded bg-slate-100 px-1.5 py-0.5 font-medium text-slate-700">p.{c.page}</span>
                <span>{c.chars} chars</span>
                {c.has_table && <span className="rounded bg-amber-100 px-1.5 py-0.5 text-amber-800">table on page</span>}
                <button className="ml-auto text-blue-600 hover:underline" onClick={() => setOpen(open === c.id ? null : c.id)}>
                  {open === c.id ? "collapse" : "expand"}
                </button>
              </div>
              <pre className={`whitespace-pre-wrap break-words text-xs leading-relaxed text-slate-700 ${open === c.id ? "" : "line-clamp-3"}`}>
                {c.text}
              </pre>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
