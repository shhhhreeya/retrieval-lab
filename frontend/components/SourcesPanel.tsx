"use client";

import { useState } from "react";
import { assetUrl, type Source } from "@/lib/api";

type Props = { sources: Source[] | null; active: number; onActive: (n: number) => void };

export default function SourcesPanel({ sources, active, onActive }: Props) {
  const [tab, setTab] = useState<"page" | "chunk">("page");
  const current = sources?.find((s) => s.n === active) ?? sources?.[0];

  return (
    <aside className="flex h-full min-w-0 flex-col border-l border-slate-200 bg-white">
      <div className="border-b border-slate-200 p-4">
        <h2 className="text-sm font-semibold">Citations</h2>
        <p className="text-xs text-slate-500">Exact page and chunk behind each answer</p>
      </div>

      {!sources || sources.length === 0 || !current ? (
        <p className="p-4 text-sm text-slate-400">Ask a question, then click a citation number to inspect its source.</p>
      ) : (
        <>
          <div className="flex gap-1.5 overflow-x-auto border-b border-slate-200 p-3">
            {sources.map((s) => (
              <button
                key={s.n}
                onClick={() => onActive(s.n)}
                className={`shrink-0 rounded-md border px-2 py-1 text-xs ${
                  s.n === current.n ? "border-blue-500 bg-blue-50 text-blue-700" : "border-slate-200 hover:bg-slate-100"
                }`}
              >
                [{s.n}] p.{s.page}
              </button>
            ))}
          </div>

          <div className="border-b border-slate-200 px-4 py-2 text-xs text-slate-600">
            <div className="truncate font-medium" title={current.filename}>{current.filename}</div>
            <div className="mt-0.5 flex flex-wrap items-center gap-2">
              <span>Page {current.page}</span>
              {current.has_table && <span className="rounded bg-amber-100 px-1.5 py-0.5 text-amber-800">table on page</span>}
              <span className="text-slate-400">score {current.score.toFixed(3)}</span>
            </div>
          </div>

          <div className="flex gap-4 border-b border-slate-200 px-4 text-xs">
            {(["page", "chunk"] as const).map((t) => (
              <button
                key={t}
                onClick={() => setTab(t)}
                className={`-mb-px border-b-2 py-2 ${tab === t ? "border-blue-600 font-medium text-blue-700" : "border-transparent text-slate-500"}`}
              >
                {t === "page" ? "Page (original)" : "Retrieved chunk"}
              </button>
            ))}
          </div>

          <div className="flex-1 overflow-y-auto p-4">
            {tab === "page" ? (
              current.page_image ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img src={assetUrl(current.page_image)!} alt={`${current.filename} page ${current.page}`} className="w-full rounded border border-slate-200" />
              ) : (
                <p className="text-sm text-slate-400">No page image available.</p>
              )
            ) : (
              <pre className="whitespace-pre-wrap break-words rounded-lg bg-slate-50 p-3 text-xs leading-relaxed text-slate-700">
                {current.text}
              </pre>
            )}
          </div>
        </>
      )}
    </aside>
  );
}
