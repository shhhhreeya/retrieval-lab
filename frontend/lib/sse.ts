/** SSE buffer ko complete events me todta hai; adhoora hissa `rest` me wapas aata hai. */
export function parseSSE<T = unknown>(buffer: string): { events: T[]; rest: string } {
  const parts = buffer.replace(/\r\n/g, "\n").split("\n\n");
  const rest = parts.pop() ?? "";
  const events: T[] = [];
  for (const block of parts) {
    const data = block
      .split("\n")
      .filter((l) => l.startsWith("data:"))
      .map((l) => l.slice(5).trimStart())
      .join("\n");
    if (!data) continue;
    try {
      events.push(JSON.parse(data) as T);
    } catch {
      /* kharab event skip */
    }
  }
  return { events, rest };
}
