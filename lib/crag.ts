import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import type { Document } from "@langchain/core/documents";

// Corrective RAG (Yan et al., 2024) — adapted for a closed-corpus NotebookLM:
//   1. Retrieve k candidate chunks.
//   2. Grade each chunk for relevance to the question.
//   3. Drop irrelevant chunks.
//   4. If all chunks were irrelevant, rewrite the question (different phrasing /
//      synonyms / broader formulation) and retrieve again, then re-grade.
//   5. If still nothing relevant, refuse instead of hallucinating.
//
// The original CRAG paper falls back to web search when retrieval is bad. We
// can't do that here because the assignment requires answers to come from the
// uploaded document only — so the fallback is "I couldn't find that."

function makeFlash(temperature = 0) {
  return new ChatGoogleGenerativeAI({
    model: "gemini-2.5-flash",
    temperature,
    apiKey: process.env.GOOGLE_API_KEY,
  });
}

function extractText(content: unknown): string {
  if (typeof content === "string") return content;
  return JSON.stringify(content);
}

function tryParseJson<T>(text: string): T | null {
  // Models sometimes wrap JSON in ```json fences. Strip them.
  const cleaned = text
    .replace(/```json\s*/gi, "")
    .replace(/```\s*/g, "")
    .trim();
  try {
    return JSON.parse(cleaned) as T;
  } catch {
    return null;
  }
}

const BATCH_GRADE_PROMPT = `You are a strict relevance grader. For each chunk below, decide whether it contains information that could help answer the user's question.

- true = the chunk has facts, definitions, examples, or descriptions directly related to the question
- false = the chunk is off-topic, only tangentially related, or contains no usable information

Question:
{question}

Chunks (numbered):
{chunks}

Return JSON ONLY in this exact shape, an array of booleans in the same order as the chunks:
{"grades": [true, false, true]}`;

export async function gradeChunks(
  question: string,
  chunks: Document[],
): Promise<boolean[]> {
  if (chunks.length === 0) return [];

  const chunksText = chunks
    .map((c, i) => `[${i + 1}]\n${c.pageContent}`)
    .join("\n\n---\n\n");
  const prompt = BATCH_GRADE_PROMPT.replace("{question}", question).replace(
    "{chunks}",
    chunksText,
  );

  const llm = makeFlash(0);
  const resp = await llm.invoke([["human", prompt]]);
  const text = extractText(resp.content);

  const parsed = tryParseJson<{ grades?: unknown[] }>(text);
  const grades = parsed?.grades;
  if (Array.isArray(grades) && grades.length === chunks.length) {
    return grades.map((g) => g === true);
  }

  // If grading fails to parse, default to keeping everything so we don't
  // accidentally suppress answers — generation will still refuse if the
  // chunks really are irrelevant.
  return chunks.map(() => true);
}

const REWRITE_PROMPT = `The following question returned no relevant results from a vector search over a document. Rewrite it to use different phrasing, synonyms, or a more general formulation that might better match how the document phrases things. Keep the same intent.

Output ONLY the rewritten question, no preamble, no quotes.

Original question: {question}`;

export async function rewriteQuery(question: string): Promise<string> {
  const llm = makeFlash(0.3);
  const resp = await llm.invoke([
    ["human", REWRITE_PROMPT.replace("{question}", question)],
  ]);
  const text = extractText(resp.content).trim();
  // Strip surrounding quotes the model sometimes adds.
  return text.replace(/^["']+|["']+$/g, "").trim();
}
