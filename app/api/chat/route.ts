import { NextRequest } from "next/server";
import { ChatGroq } from "@langchain/groq";
import type { Document } from "@langchain/core/documents";

import { retrieve } from "@/lib/vectorStore";
import {
  evaluateChunks,
  decideAction,
  rewriteQuery,
  LOWER_THRESHOLD,
  type CragAction,
  type ScoredChunk,
} from "@/lib/crag";
import { judgeAnswer, answerNeedsRetry, type Verdict } from "@/lib/judge";

export const runtime = "nodejs";
export const maxDuration = 60;

const GEN_MODEL = "llama-3.3-70b-versatile";

const SYSTEM_PROMPT = `You are a NotebookLM-style assistant. Answer the user's question using ONLY the context excerpts below, which were retrieved from a document the user uploaded and pre-filtered for relevance.

Rules:
- If the answer is not contained in the context, say "I couldn't find that in the document." Do not use outside knowledge.
- Quote or paraphrase faithfully. Do not invent facts, numbers, or names.
- When useful, cite page numbers in parentheses, e.g. (p. 4).
- Keep answers concise unless the user asks for detail.`;

const REFUSAL =
  "I couldn't find that in the document. The retrieved passages didn't appear relevant to your question, even after rephrasing.";

// Retrieve k=6; the evaluator scores them and we keep the relevant ones.
const INITIAL_K = 6;

type RetrievalTrace = {
  query: string;
  action: CragAction;
  retrieved: number;
  scores: number[];
  kept: number;
};

type Trace = {
  passes: RetrievalTrace[];
  rewrittenQuery: string | null;
  refinedFrom: number | null;
  refinedTo: number | null;
  judge: Verdict | null;
  regenerated: boolean;
};

function buildContext(chunks: Document[]): string {
  return chunks
    .map((c, i) => {
      const page = c.metadata?.pageNumber;
      const header = page ? `[chunk ${i + 1}, page ${page}]` : `[chunk ${i + 1}]`;
      return `${header}\n${c.pageContent}`;
    })
    .join("\n\n---\n\n");
}

function makeGenerator() {
  return new ChatGroq({
    model: GEN_MODEL,
    temperature: 0.2,
    apiKey: process.env.GROQ_API_KEY,
  });
}

function buildPrompt(
  query: string,
  context: string,
  feedback?: string,
): [string, string][] {
  const human = feedback
    ? `Context:\n${context}\n\nQuestion: ${query}\n\nA previous answer was rejected by a grader for this reason: "${feedback}". Write a corrected answer that fixes it. Stay strictly grounded in the context above — if the context does not contain the answer, say "I couldn't find that in the document."`
    : `Context:\n${context}\n\nQuestion: ${query}`;
  return [
    ["system", SYSTEM_PROMPT],
    ["human", human],
  ];
}

// ─── One CRAG retrieval + evaluate (+inline refine) pass for a query ─────────
async function correctiveRetrieve(
  query: string,
  documentId: string,
): Promise<{ kept: Document[]; trace: RetrievalTrace }> {
  const chunks = await retrieve(query, documentId, INITIAL_K);
  const scored: ScoredChunk[] = await evaluateChunks(query, chunks);
  const action = decideAction(scored);

  // CORRECT/AMBIGUOUS → keep chunks above the noise floor; INCORRECT → keep none.
  // `scored[i].chunk` is already refined to its knowledge strip by evaluateChunks.
  const kept =
    action === "INCORRECT"
      ? []
      : scored.filter((s) => s.score > LOWER_THRESHOLD).map((s) => s.chunk);

  return {
    kept,
    trace: {
      query,
      action,
      retrieved: chunks.length,
      scores: scored.map((s) => Math.round(s.score * 100) / 100),
      kept: kept.length,
    },
  };
}

// Server-Sent-Events helpers. We stream the answer token-by-token so the user
// sees text immediately, then emit a final "meta" event with sources + the
// (post-generation) judge verdict and full trace.
function sse(event: string, data: unknown) {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

export async function POST(req: NextRequest) {
  const { query, documentId } = await req.json();

  if (!query || typeof query !== "string") {
    return Response.json({ error: "Missing query" }, { status: 400 });
  }
  if (!documentId || typeof documentId !== "string") {
    return Response.json({ error: "Missing documentId" }, { status: 400 });
  }

  const encoder = new TextEncoder();

  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (event: string, data: unknown) =>
        controller.enqueue(encoder.encode(sse(event, data)));

      const trace: Trace = {
        passes: [],
        rewrittenQuery: null,
        refinedFrom: null,
        refinedTo: null,
        judge: null,
        regenerated: false,
      };

      try {
        // ─── CRAG: retrieve → evaluate → decide ────────────────────────────
        let { kept, trace: pass1 } = await correctiveRetrieve(query, documentId);
        trace.passes.push(pass1);

        // ─── Corrective action: rewrite + retry if nothing relevant ────────
        if (kept.length === 0) {
          const rewritten = await rewriteQuery(query);
          trace.rewrittenQuery = rewritten;
          const retry = await correctiveRetrieve(rewritten, documentId);
          kept = retry.kept;
          trace.passes.push(retry.trace);
        }

        // ─── Refuse if still nothing relevant ──────────────────────────────
        if (kept.length === 0) {
          send("token", { text: REFUSAL });
          send("meta", { sources: [], trace });
          controller.close();
          return;
        }

        // Knowledge strips were produced inline during evaluation.
        trace.refinedFrom = kept.length;
        trace.refinedTo = kept.length;

        const context = buildContext(kept);
        const llm = makeGenerator();

        // ─── Stream the answer ─────────────────────────────────────────────
        let answer = "";
        const gen = await llm.stream(buildPrompt(query, context));
        for await (const part of gen) {
          const text =
            typeof part.content === "string"
              ? part.content
              : JSON.stringify(part.content);
          if (text) {
            answer += text;
            send("token", { text });
          }
        }

        // ─── LLM-as-judge over the streamed answer ─────────────────────────
        // The user is already reading the answer while this runs.
        let verdict = await judgeAnswer(query, answer, kept);

        // ─── Regenerate once if not grounded; stream a correction in place ──
        if (answerNeedsRetry(verdict) && answer !== REFUSAL) {
          send("revise", { reason: verdict.feedback });

          let corrected = "";
          const reGen = await llm.stream(
            buildPrompt(query, context, verdict.feedback),
          );
          for await (const part of reGen) {
            const text =
              typeof part.content === "string"
                ? part.content
                : JSON.stringify(part.content);
            if (text) {
              corrected += text;
              send("revise-token", { text });
            }
          }

          const reVerdict = await judgeAnswer(query, corrected, kept);
          if (reVerdict.faithfulness >= verdict.faithfulness) {
            answer = corrected;
            verdict = reVerdict;
            send("revise-accept", {});
          } else {
            // Correction was worse — keep the original; tell the client to drop it.
            send("revise-reject", {});
          }
          trace.regenerated = true;
        }

        trace.judge = verdict;

        const sources = kept.map((c) => ({
          page: c.metadata?.pageNumber ?? null,
          snippet: c.pageContent.slice(0, 200),
        }));

        send("meta", { sources, trace });
        controller.close();
      } catch (err) {
        console.error("[chat] error", err);
        const message = err instanceof Error ? err.message : "Chat failed";
        send("error", { error: message });
        controller.close();
      }
    },
  });

  return new Response(stream, {
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache, no-transform",
      Connection: "keep-alive",
    },
  });
}
