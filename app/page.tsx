"use client";

import { useState, useRef, useEffect, FormEvent } from "react";

type RetrievalPass = {
  query: string;
  action: "CORRECT" | "AMBIGUOUS" | "INCORRECT";
  retrieved: number;
  scores: number[];
  kept: number;
};

type Verdict = {
  faithfulness: number;
  relevance: number;
  completeness: number;
  hallucinated: boolean;
  feedback: string;
};

type CragTrace = {
  passes: RetrievalPass[];
  rewrittenQuery: string | null;
  refinedFrom: number | null;
  refinedTo: number | null;
  judge: Verdict | null;
  regenerated: boolean;
};

type Message = {
  role: "user" | "assistant";
  content: string;
  sources?: { page: number | null; snippet: string }[];
  trace?: CragTrace;
};

type UploadedDoc = {
  documentId: string;
  documentName: string;
  chunkCount: number;
};

// ─── Inline icons (lucide-style) ────────────────────────────────────────────
type IconProps = { className?: string };
const Icon = ({ children, className }: IconProps & { children: React.ReactNode }) => (
  <svg
    xmlns="http://www.w3.org/2000/svg"
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="2"
    strokeLinecap="round"
    strokeLinejoin="round"
    className={className}
  >
    {children}
  </svg>
);

const FileTextIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z" />
    <path d="M14 2v4a2 2 0 0 0 2 2h4" />
    <path d="M10 12h4" />
    <path d="M10 16h4" />
  </Icon>
);
const UploadIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
    <polyline points="17 8 12 3 7 8" />
    <line x1="12" x2="12" y1="3" y2="15" />
  </Icon>
);
const SendIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="m22 2-7 20-4-9-9-4Z" />
    <path d="M22 2 11 13" />
  </Icon>
);
const RefreshIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8" />
    <path d="M21 3v5h-5" />
    <path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16" />
    <path d="M3 21v-5h5" />
  </Icon>
);
const SparkIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z" />
  </Icon>
);
const UserIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2" />
    <circle cx="12" cy="7" r="4" />
  </Icon>
);
const AlertIcon = (p: IconProps) => (
  <Icon {...p}>
    <circle cx="12" cy="12" r="10" />
    <line x1="12" x2="12" y1="8" y2="12" />
    <line x1="12" x2="12.01" y1="16" y2="16" />
  </Icon>
);
const ChevronDownIcon = (p: IconProps) => (
  <Icon {...p}>
    <path d="m6 9 6 6 6-6" />
  </Icon>
);

// ─── Reusable primitives ───────────────────────────────────────────────────
function Button({
  children,
  variant = "primary",
  className = "",
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "ghost" | "outline";
}) {
  const base =
    "inline-flex items-center justify-center gap-2 rounded-md text-sm font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500 focus-visible:ring-offset-2 focus-visible:ring-offset-zinc-950 disabled:pointer-events-none disabled:opacity-50";
  const variants = {
    primary:
      "bg-emerald-500 text-white hover:bg-emerald-400 h-9 px-4 shadow-sm shadow-emerald-500/20",
    ghost: "hover:bg-zinc-800/60 text-zinc-200 h-9 px-3",
    outline:
      "border border-zinc-800 bg-transparent hover:bg-zinc-900 hover:border-zinc-700 text-zinc-200 h-9 px-3",
  };
  return (
    <button className={`${base} ${variants[variant]} ${className}`} {...props}>
      {children}
    </button>
  );
}

function Badge({ children, tone = "default" }: { children: React.ReactNode; tone?: "default" | "success" | "warn" }) {
  const tones = {
    default: "bg-zinc-800 text-zinc-300 border-zinc-700",
    success: "bg-emerald-500/10 text-emerald-300 border-emerald-500/30",
    warn: "bg-amber-500/10 text-amber-300 border-amber-500/30",
  };
  return (
    <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs font-medium ${tones[tone]}`}>
      {children}
    </span>
  );
}

// ─── Main page ─────────────────────────────────────────────────────────────
export default function Home() {
  const [doc, setDoc] = useState<UploadedDoc | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [pickedFileName, setPickedFileName] = useState<string | null>(null);

  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [thinking, setThinking] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const scrollAnchorRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    scrollAnchorRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, thinking]);

  async function handleUpload(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const file = fileInputRef.current?.files?.[0];
    if (!file) return;

    setUploading(true);
    setUploadError(null);
    setMessages([]);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch("/api/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");
      setDoc(data);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  }

  async function handleAsk(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!doc || !input.trim() || thinking) return;

    const userMsg: Message = { role: "user", content: input.trim() };
    // Append the user message and an empty assistant placeholder we stream into.
    setMessages((prev) => [...prev, userMsg, { role: "assistant", content: "" }]);
    const query = userMsg.content;
    setInput("");
    setThinking(true);

    // Update the last (assistant) message in place as tokens stream in.
    const patchLast = (patch: Partial<Message>) =>
      setMessages((prev) => {
        const next = [...prev];
        const last = next[next.length - 1];
        next[next.length - 1] = { ...last, ...patch };
        return next;
      });

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, documentId: doc.documentId }),
      });
      if (!res.ok || !res.body) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.error || "Chat failed");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let original = ""; // first-pass answer
      let corrected = ""; // judge-corrected answer (if any)
      let revising = false;

      const handleEvent = (event: string, data: any) => {
        switch (event) {
          case "token":
            original += data.text;
            patchLast({ content: original });
            setThinking(false);
            break;
          case "revise":
            // Judge rejected the first answer; a correction is streaming in.
            revising = true;
            corrected = "";
            break;
          case "revise-token":
            corrected += data.text;
            patchLast({ content: corrected });
            break;
          case "revise-accept":
            patchLast({ content: corrected });
            break;
          case "revise-reject":
            patchLast({ content: original }); // correction was worse; revert
            break;
          case "meta":
            patchLast({ sources: data.sources, trace: data.trace });
            break;
          case "error":
            throw new Error(data.error || "Chat failed");
        }
        void revising;
      };

      // Parse the SSE stream: events are separated by a blank line, with
      // "event:" and "data:" lines inside each block.
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let sep: number;
        while ((sep = buffer.indexOf("\n\n")) !== -1) {
          const block = buffer.slice(0, sep);
          buffer = buffer.slice(sep + 2);

          let event = "message";
          let dataLine = "";
          for (const line of block.split("\n")) {
            if (line.startsWith("event:")) event = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
          }
          if (dataLine) handleEvent(event, JSON.parse(dataLine));
        }
      }
    } catch (err) {
      patchLast({
        content: `Error: ${err instanceof Error ? err.message : "unknown"}`,
      });
    } finally {
      setThinking(false);
    }
  }

  function reset() {
    setDoc(null);
    setMessages([]);
    setInput("");
    setUploadError(null);
    setPickedFileName(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  }

  return (
    <div className="flex min-h-screen flex-col">
      {/* ─── Header ─── */}
      <header className="sticky top-0 z-10 border-b border-zinc-800/60 bg-zinc-950/80 backdrop-blur">
        <div className="mx-auto flex max-w-3xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/10 ring-1 ring-emerald-500/30">
              <SparkIcon className="h-4 w-4 text-emerald-400" />
            </div>
            <div>
              <h1 className="text-sm font-semibold tracking-tight text-zinc-100">
                NotebookLM RAG
              </h1>
              <p className="text-xs text-zinc-500">Corrective RAG · Groq · Qdrant</p>
            </div>
          </div>
          {doc && (
            <Button variant="outline" onClick={reset} className="text-xs">
              <RefreshIcon className="h-3.5 w-3.5" />
              New document
            </Button>
          )}
        </div>
      </header>

      <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col px-6 py-8">
        {!doc ? (
          /* ─── Empty state: upload card ─── */
          <div className="flex flex-1 items-center justify-center">
            <form
              onSubmit={handleUpload}
              className="w-full max-w-md rounded-xl border border-zinc-800 bg-zinc-900/60 p-6 shadow-xl shadow-black/30"
            >
              <div className="mb-5 flex items-start gap-3">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-zinc-800 ring-1 ring-zinc-700">
                  <FileTextIcon className="h-5 w-5 text-zinc-300" />
                </div>
                <div>
                  <h2 className="text-base font-semibold tracking-tight text-zinc-100">
                    Upload a document
                  </h2>
                  <p className="mt-0.5 text-sm text-zinc-400">
                    PDF or plain text. Chunked, embedded, and indexed for retrieval.
                  </p>
                </div>
              </div>

              <label
                htmlFor="file"
                className={`group flex cursor-pointer flex-col items-center justify-center gap-2 rounded-lg border border-dashed px-6 py-8 text-center transition-colors ${
                  uploading
                    ? "border-zinc-700 bg-zinc-800/30"
                    : "border-zinc-700 bg-zinc-900/40 hover:border-emerald-500/50 hover:bg-zinc-900"
                }`}
              >
                <UploadIcon className="h-6 w-6 text-zinc-500 transition-colors group-hover:text-emerald-400" />
                <div className="text-sm font-medium text-zinc-200">
                  {pickedFileName ?? "Click to select a file"}
                </div>
                <div className="text-xs text-zinc-500">PDF or .txt · max ~4 MB</div>
                <input
                  id="file"
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf,.txt"
                  className="hidden"
                  disabled={uploading}
                  onChange={(e) => setPickedFileName(e.target.files?.[0]?.name ?? null)}
                />
              </label>

              <Button type="submit" disabled={uploading || !pickedFileName} className="mt-5 w-full">
                {uploading ? (
                  <>
                    <span className="flex gap-1">
                      <span className="dot h-1.5 w-1.5 rounded-full bg-white" />
                      <span className="dot h-1.5 w-1.5 rounded-full bg-white" />
                      <span className="dot h-1.5 w-1.5 rounded-full bg-white" />
                    </span>
                    Indexing…
                  </>
                ) : (
                  <>
                    <UploadIcon className="h-4 w-4" />
                    Upload & index
                  </>
                )}
              </Button>

              {uploading && (
                <p className="mt-3 text-center text-xs text-zinc-500">
                  Parsing → chunking → embedding → indexing. Can take 10–60s.
                </p>
              )}

              {uploadError && (
                <div className="mt-4 flex items-start gap-2 rounded-md border border-red-500/30 bg-red-500/10 px-3 py-2 text-sm text-red-300">
                  <AlertIcon className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{uploadError}</span>
                </div>
              )}
            </form>
          </div>
        ) : (
          /* ─── Chat panel ─── */
          <>
            {/* Document info strip */}
            <div className="mb-6 flex items-center gap-3 rounded-lg border border-zinc-800 bg-zinc-900/60 px-4 py-3">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md bg-emerald-500/10 ring-1 ring-emerald-500/20">
                <FileTextIcon className="h-4 w-4 text-emerald-400" />
              </div>
              <div className="min-w-0 flex-1">
                <div className="truncate text-sm font-medium text-zinc-100">
                  {doc.documentName}
                </div>
                <div className="mt-0.5 flex items-center gap-2 text-xs text-zinc-500">
                  <Badge>{doc.chunkCount} chunks</Badge>
                  <span className="font-mono">{doc.documentId.slice(0, 8)}</span>
                </div>
              </div>
            </div>

            {/* Messages */}
            <div className="flex-1 space-y-4 pb-4">
              {messages.length === 0 && <EmptyChatPrompt docName={doc.documentName} />}

              {messages.map((m, i) => (
                <MessageBubble key={i} message={m} />
              ))}

              <div ref={scrollAnchorRef} />
            </div>

            {/* Composer */}
            <form
              onSubmit={handleAsk}
              className="sticky bottom-4 mt-2 flex items-center gap-2 rounded-xl border border-zinc-800 bg-zinc-900/80 p-2 shadow-xl shadow-black/30 backdrop-blur"
            >
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={`Ask about ${doc.documentName}…`}
                className="flex-1 bg-transparent px-3 py-1.5 text-sm text-zinc-100 placeholder:text-zinc-500 focus:outline-none"
                disabled={thinking}
                autoFocus
              />
              <Button type="submit" disabled={thinking || !input.trim()}>
                <SendIcon className="h-4 w-4" />
                <span className="sr-only md:not-sr-only">Ask</span>
              </Button>
            </form>
          </>
        )}
      </main>

      <footer className="border-t border-zinc-800/60 px-6 py-4">
        <p className="mx-auto max-w-3xl text-center text-xs text-zinc-600">
          Corrective RAG + LLM-as-judge · RecursiveCharacterTextSplitter (1000/200) ·
          gemini-embedding-001 · Qdrant · Groq llama-3.3-70b
        </p>
      </footer>
    </div>
  );
}

// ─── Sub-components ─────────────────────────────────────────────────────────
function EmptyChatPrompt({ docName }: { docName: string }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-zinc-800 px-6 py-12 text-center">
      <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-full bg-zinc-800 ring-1 ring-zinc-700">
        <SparkIcon className="h-5 w-5 text-zinc-400" />
      </div>
      <h3 className="text-sm font-medium text-zinc-200">Ready to chat with your document</h3>
      <p className="mt-1 max-w-sm text-xs text-zinc-500">
        Ask anything about{" "}
        <span className="text-zinc-300">{docName}</span>. Answers are grounded in the
        document — the corrective loop will refuse to hallucinate.
      </p>
    </div>
  );
}

function MessageBubble({ message }: { message: Message }) {
  if (message.role === "user") {
    return (
      <div className="flex items-start justify-end gap-3">
        <div className="max-w-[80%] rounded-2xl rounded-tr-sm bg-emerald-500/15 px-4 py-2.5 text-sm text-zinc-100 ring-1 ring-emerald-500/20">
          {message.content}
        </div>
        <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-zinc-800 ring-1 ring-zinc-700">
          <UserIcon className="h-3.5 w-3.5 text-zinc-300" />
        </div>
      </div>
    );
  }

  return (
    <div className="flex items-start gap-3">
      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-emerald-500/10 ring-1 ring-emerald-500/30">
        <SparkIcon className="h-3.5 w-3.5 text-emerald-400" />
      </div>
      <div className="min-w-0 flex-1 space-y-2">
        <div className="rounded-2xl rounded-tl-sm border border-zinc-800 bg-zinc-900/60 px-4 py-3">
          {message.content ? (
            <div className="whitespace-pre-wrap text-sm leading-relaxed text-zinc-100">
              {message.content}
            </div>
          ) : (
            // Empty assistant message = still retrieving / waiting for first token.
            <span className="flex gap-1.5">
              <span className="dot h-1.5 w-1.5 rounded-full bg-zinc-400" />
              <span className="dot h-1.5 w-1.5 rounded-full bg-zinc-400" />
              <span className="dot h-1.5 w-1.5 rounded-full bg-zinc-400" />
            </span>
          )}
        </div>

        {message.trace && <TraceCard trace={message.trace} />}
        {message.sources && message.sources.length > 0 && (
          <SourcesCard sources={message.sources} />
        )}
      </div>
    </div>
  );
}

const ACTION_TONE: Record<RetrievalPass["action"], "success" | "warn" | "default"> = {
  CORRECT: "success",
  AMBIGUOUS: "warn",
  INCORRECT: "default",
};

function scoreColor(s: number) {
  if (s >= 0.7) return "text-emerald-400";
  if (s > 0.3) return "text-amber-400";
  return "text-zinc-500";
}

function TraceCard({ trace }: { trace: CragTrace }) {
  const rewrote = trace.rewrittenQuery != null;
  const judge = trace.judge;
  // Headline badge: judge verdict if we have one, else the final retrieval action.
  const finalPass = trace.passes[trace.passes.length - 1];
  return (
    <details className="group rounded-lg border border-zinc-800/80 bg-zinc-900/40 text-xs">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-2 px-3 py-2 text-zinc-400 hover:text-zinc-200">
        <span className="flex flex-wrap items-center gap-2">
          <SparkIcon className="h-3 w-3" />
          <span className="font-medium">CRAG trace</span>
          {finalPass && (
            <Badge tone={ACTION_TONE[finalPass.action]}>{finalPass.action.toLowerCase()}</Badge>
          )}
          {rewrote && <Badge tone="warn">rewrote query</Badge>}
          {judge && (
            <Badge tone={judge.hallucinated ? "warn" : "success"}>
              faithful {Math.round(judge.faithfulness * 100)}%
            </Badge>
          )}
        </span>
        <ChevronDownIcon className="h-3.5 w-3.5 shrink-0 transition-transform group-open:rotate-180" />
      </summary>
      <div className="space-y-2.5 border-t border-zinc-800/80 px-3 py-2.5 font-mono text-zinc-400">
        {/* Retrieval + evaluation passes */}
        {trace.passes.map((p, i) => (
          <div key={i} className="space-y-1">
            <div className="flex items-center gap-1.5">
              <span className="text-zinc-500">{i === 0 ? "retrieve" : "↻ retry"}</span>
              <span className={ACTION_TONE[p.action] === "success" ? "text-emerald-400" : ACTION_TONE[p.action] === "warn" ? "text-amber-400" : "text-zinc-400"}>
                {p.action}
              </span>
              <span className="text-zinc-600">·</span>
              <span>
                got <span className="text-zinc-200">{p.retrieved}</span>, kept{" "}
                <span className="text-emerald-400">{p.kept}</span>
              </span>
            </div>
            {i > 0 && (
              <div className="break-words text-zinc-300">→ &quot;{p.query}&quot;</div>
            )}
            {p.scores.length > 0 && (
              <div className="flex flex-wrap gap-1">
                {p.scores.map((s, j) => (
                  <span key={j} className={`rounded bg-zinc-950/60 px-1.5 py-0.5 ${scoreColor(s)}`}>
                    {s.toFixed(2)}
                  </span>
                ))}
              </div>
            )}
          </div>
        ))}

        {/* Knowledge refinement */}
        {trace.refinedFrom != null && (
          <div className="border-t border-zinc-800/60 pt-2">
            refine: <span className="text-zinc-200">{trace.refinedFrom}</span> chunks →{" "}
            <span className="text-emerald-400">{trace.refinedTo}</span> knowledge strips
          </div>
        )}

        {/* LLM-as-judge verdict */}
        {judge && (
          <div className="space-y-1 border-t border-zinc-800/60 pt-2">
            <div className="text-zinc-500">llm-as-judge</div>
            <div className="flex flex-wrap gap-x-3 gap-y-0.5">
              <span>
                faithful <span className={scoreColor(judge.faithfulness)}>{judge.faithfulness.toFixed(2)}</span>
              </span>
              <span>
                relevant <span className={scoreColor(judge.relevance)}>{judge.relevance.toFixed(2)}</span>
              </span>
              <span>
                complete <span className={scoreColor(judge.completeness)}>{judge.completeness.toFixed(2)}</span>
              </span>
            </div>
            {trace.regenerated && (
              <div className="text-amber-400">↻ answer regenerated after judge feedback</div>
            )}
            {judge.feedback && judge.feedback !== "ok" && (
              <div className="break-words text-zinc-300">“{judge.feedback}”</div>
            )}
          </div>
        )}
      </div>
    </details>
  );
}

function SourcesCard({ sources }: { sources: { page: number | null; snippet: string }[] }) {
  return (
    <details className="group rounded-lg border border-zinc-800/80 bg-zinc-900/40 text-xs">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-2 px-3 py-2 text-zinc-400 hover:text-zinc-200">
        <span className="flex items-center gap-2">
          <FileTextIcon className="h-3 w-3" />
          <span className="font-medium">
            {sources.length} source{sources.length === 1 ? "" : "s"}
          </span>
        </span>
        <ChevronDownIcon className="h-3.5 w-3.5 transition-transform group-open:rotate-180" />
      </summary>
      <ul className="space-y-2 border-t border-zinc-800/80 p-3">
        {sources.map((s, j) => (
          <li
            key={j}
            className="rounded-md border border-zinc-800/80 bg-zinc-950/60 px-3 py-2 leading-relaxed text-zinc-400"
          >
            {s.page != null && (
              <Badge>
                <span className="text-[10px]">p. {s.page}</span>
              </Badge>
            )}
            <span className="ml-2 text-zinc-300">{s.snippet}…</span>
          </li>
        ))}
      </ul>
    </details>
  );
}
