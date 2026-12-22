"use client";

import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";
import type { Source } from "@/lib/api";

export type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  streaming?: boolean;
  error?: string;
};

type Props = {
  messages: Message[];
  busy: boolean;
  disabledReason: string | null;
  onSend: (q: string) => void;
  onCite: (msgId: string, n: number) => void;
  onStop: () => void;
  onRetry: (msgId: string) => void;
};

const EXAMPLES = [
  "What optimizer and hyperparameters were used to train the model?",
  "Summarize the main contribution of this paper.",
  "Which table compares the results, and what are the key numbers?",
];

/** "[1]" / "[2][3]" ko clickable citation links me badalta hai (math ke andar nahi). */
function linkCitations(text: string): string {
  return text.replace(/\[(\d{1,2})\]/g, (_m, n) => `[\\[${n}\\]](#cite-${n})`);
}

/** LLM aksar "text $$formula$$ [1]" ek hi line me deta hai; $$ ko alag block bana do taaki formula display-style me dikhe. */
function normalizeMath(text: string): string {
  return text.replace(/\$\$([\s\S]+?)\$\$/g, (_m, f) => `\n\n$$\n${String(f).trim()}\n$$\n\n`);
}

export default function ChatPanel({ messages, busy, disabledReason, onSend, onCite, onStop, onRetry }: Props) {
  const [input, setInput] = useState("");
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const send = () => {
    const q = input.trim();
    if (!q || busy || disabledReason) return;
    setInput("");
    onSend(q);
  };

  return (
    <main className="flex h-full min-w-0 flex-col">
      <div className="flex-1 space-y-4 overflow-y-auto p-6">
        {messages.length === 0 && (
          <div className="mx-auto mt-16 max-w-xl text-center">
            <h2 className="text-xl font-semibold">Ask your documents anything</h2>
            <p className="mt-1 text-sm text-slate-500">
              {disabledReason ?? "Answers come with citations. Click [1], [2]… to see the exact page."}
            </p>
            {!disabledReason && (
              <div className="mt-6 space-y-2">
                {EXAMPLES.map((ex) => (
                  <button
                    key={ex}
                    onClick={() => setInput(ex)}
                    className="block w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-left text-sm hover:bg-slate-100"
                  >
                    {ex}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}

        {messages.map((m) =>
          m.role === "user" ? (
            <div key={m.id} className="ml-auto max-w-[80%] rounded-2xl bg-slate-900 px-4 py-2 text-sm text-white">
              {m.content}
            </div>
          ) : (
            <div key={m.id} className="max-w-[90%] rounded-2xl border border-slate-200 bg-white px-4 py-3 text-sm shadow-sm">
              {m.error ? (
                <div className="flex items-start justify-between gap-3 text-red-600">
                  <p>{m.error}</p>
                  <button
                    onClick={() => onRetry(m.id)}
                    disabled={busy}
                    className="shrink-0 rounded-md border border-red-200 px-2 py-0.5 text-xs hover:bg-red-50 disabled:opacity-40"
                  >
                    Retry
                  </button>
                </div>
              ) : (
                <div className="answer">
                  <ReactMarkdown
                    remarkPlugins={[remarkMath]}
                    rehypePlugins={[rehypeKatex]}
                    components={{
                      a: ({ href, children }) => {
                        const match = href?.match(/^#cite-(\d+)$/);
                        if (!match) return <a href={href} className="text-blue-600 underline">{children}</a>;
                        const n = Number(match[1]);
                        return (
                          <button
                            onClick={() => onCite(m.id, n)}
                            className="mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded bg-blue-100 px-1 align-baseline text-[11px] font-semibold text-blue-700 hover:bg-blue-200"
                            title={m.sources?.[n - 1] ? `${m.sources[n - 1].filename}, p.${m.sources[n - 1].page}` : undefined}
                          >
                            {n}
                          </button>
                        );
                      },
                    }}
                  >
                    {linkCitations(normalizeMath(m.content))}
                  </ReactMarkdown>
                  {m.streaming && <span className="ml-0.5 inline-block h-4 w-1.5 animate-pulse bg-slate-400 align-middle" />}
                </div>
              )}
              {m.sources && m.sources.length > 0 && !m.streaming && (
                <div className="mt-2 flex flex-wrap gap-1.5 border-t border-slate-100 pt-2">
                  {m.sources.map((s) => (
                    <button
                      key={s.n}
                      onClick={() => onCite(m.id, s.n)}
                      className="rounded-full border border-slate-200 px-2 py-0.5 text-[11px] text-slate-600 hover:bg-slate-100"
                    >
                      [{s.n}] {s.filename.replace(/\.pdf$/i, "")} · p.{s.page}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ),
        )}
        <div ref={bottom} />
      </div>

      <div className="border-t border-slate-200 bg-white p-4">
        <div className="mx-auto flex max-w-3xl items-end gap-2">
          <textarea
            rows={1}
            value={input}
            disabled={!!disabledReason}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send();
              }
            }}
            placeholder={disabledReason ?? "Ask a question… (Enter to send, Shift+Enter for newline)"}
            className="max-h-40 min-h-[40px] flex-1 resize-none rounded-lg border border-slate-300 px-3 py-2 text-sm disabled:bg-slate-100"
          />
          {busy ? (
            <button onClick={onStop} className="rounded-lg border border-slate-300 px-4 py-2 text-sm hover:bg-slate-100">Stop</button>
          ) : (
            <button
              onClick={send}
              disabled={!input.trim() || !!disabledReason}
              className="rounded-lg bg-slate-900 px-4 py-2 text-sm text-white hover:bg-slate-700 disabled:opacity-40"
            >
              Send
            </button>
          )}
        </div>
      </div>
    </main>
  );
}
