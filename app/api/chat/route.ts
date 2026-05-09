import { NextRequest, NextResponse } from "next/server";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";

import { retrieve } from "@/lib/vectorStore";
import { gradeChunks, rewriteQuery } from "@/lib/crag";

export const runtime = "nodejs";
export const maxDuration = 60;

const SYSTEM_PROMPT = `You are a NotebookLM-style assistant. Answer the user's question using ONLY the context excerpts below, which were retrieved from a document the user uploaded and pre-filtered for relevance.

Rules:
- If the answer is not contained in the context, say "I couldn't find that in the document." Do not use outside knowledge.
- Quote or paraphrase faithfully. Do not invent facts, numbers, or names.
- When useful, cite page numbers in parentheses, e.g. (p. 4).
- Keep answers concise unless the user asks for detail.`;

// Retrieve k=6, after grading we want ~4 good chunks to feed the generator.
const INITIAL_K = 6;

export async function POST(req: NextRequest) {
  try {
    const { query, documentId } = await req.json();

    if (!query || typeof query !== "string") {
      return NextResponse.json({ error: "Missing query" }, { status: 400 });
    }
    if (!documentId || typeof documentId !== "string") {
      return NextResponse.json({ error: "Missing documentId" }, { status: 400 });
    }

    // ─── CRAG step 1: initial retrieval ────────────────────────────────────
    let chunks = await retrieve(query, documentId, INITIAL_K);

    // ─── CRAG step 2: grade chunks for relevance ───────────────────────────
    let grades = await gradeChunks(query, chunks);
    let kept = chunks.filter((_, i) => grades[i]);

    const trace: {
      initialRetrieved: number;
      initialKept: number;
      rewrittenQuery: string | null;
      retryRetrieved: number | null;
      retryKept: number | null;
      finalQuery: string;
    } = {
      initialRetrieved: chunks.length,
      initialKept: kept.length,
      rewrittenQuery: null,
      retryRetrieved: null,
      retryKept: null,
      finalQuery: query,
    };

    // ─── CRAG step 3: corrective loop ──────────────────────────────────────
    // If everything was graded irrelevant (or nothing retrieved), rewrite the
    // query and try once more.
    if (kept.length === 0) {
      const rewritten = await rewriteQuery(query);
      trace.rewrittenQuery = rewritten;

      const retryChunks = await retrieve(rewritten, documentId, INITIAL_K);
      const retryGrades = await gradeChunks(query, retryChunks);
      kept = retryChunks.filter((_, i) => retryGrades[i]);

      trace.retryRetrieved = retryChunks.length;
      trace.retryKept = kept.length;
      trace.finalQuery = rewritten;
    }

    // ─── CRAG step 4: refuse if still nothing relevant ─────────────────────
    if (kept.length === 0) {
      return NextResponse.json({
        answer:
          "I couldn't find that in the document. The retrieved passages didn't appear relevant to your question, even after rephrasing.",
        sources: [],
        trace,
      });
    }

    // ─── CRAG step 5: generate from filtered chunks ────────────────────────
    const context = kept
      .map((c, i) => {
        const page = c.metadata?.pageNumber;
        const header = page ? `[chunk ${i + 1}, page ${page}]` : `[chunk ${i + 1}]`;
        return `${header}\n${c.pageContent}`;
      })
      .join("\n\n---\n\n");

    const llm = new ChatGoogleGenerativeAI({
      model: "gemini-2.5-flash",
      temperature: 0.2,
      apiKey: process.env.GOOGLE_API_KEY,
    });

    const response = await llm.invoke([
      ["system", SYSTEM_PROMPT],
      ["human", `Context:\n${context}\n\nQuestion: ${query}`],
    ]);

    const answer =
      typeof response.content === "string"
        ? response.content
        : JSON.stringify(response.content);

    const sources = kept.map((c) => ({
      page: c.metadata?.pageNumber ?? null,
      snippet: c.pageContent.slice(0, 200),
    }));

    return NextResponse.json({ answer, sources, trace });
  } catch (err) {
    console.error("[chat] error", err);
    const message = err instanceof Error ? err.message : "Chat failed";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
