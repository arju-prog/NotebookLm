import { ChatGroq } from "@langchain/groq";
import type { Document } from "@langchain/core/documents";

// Corrective RAG (Yan et al., 2024) — adapted for a closed-corpus NotebookLM.
//
// The paper's pipeline is:
//   1. Retrieve k candidate documents.
//   2. A *retrieval evaluator* scores each document's relevance to the query
//      and produces a confidence degree.
//   3. Those scores trigger one of three actions:
//        CORRECT   — at least one strongly-relevant doc → refine & keep.
//        INCORRECT — nothing relevant → discard all, take a corrective action.
//        AMBIGUOUS — weakly relevant → do both (refine what we have AND correct).
//   4. *Knowledge refinement* (decompose-then-recompose): break each kept doc
//      into "knowledge strips", score the strips, and keep only the relevant
//      ones — this strips noise out of otherwise-long chunks.
//   5. The corrective action in the paper is web search. We're a closed corpus
//      (answers must come from the uploaded doc only), so our corrective action
//      is query rewriting + re-retrieval instead.
//
// Everything here uses gemini-2.5-flash at temperature 0 for the graders so
// scoring is as deterministic as the model allows.

// Groq's Llama 3.3 70B — fast inference with a generous free-tier rate limit,
// which is why we use it for the graders/rewriter (and generation) instead of
// the heavily rate-limited Gemini free tier.
const GRADER_MODEL = "llama-3.3-70b-versatile";

// Score thresholds that map the evaluator's [0,1] confidence onto the three
// CRAG actions. Tuned conservatively: a chunk needs > 0.7 to be "clearly
// relevant", and anything <= 0.3 is treated as noise and dropped outright.
export const UPPER_THRESHOLD = 0.7;
export const LOWER_THRESHOLD = 0.3;

export type CragAction = "CORRECT" | "AMBIGUOUS" | "INCORRECT";

export type ScoredChunk = {
  chunk: Document; // already refined to its relevant strip when score > floor
  score: number;
};

function makeGrader(temperature = 0) {
  return new ChatGroq({
    model: GRADER_MODEL,
    temperature,
    apiKey: process.env.GROQ_API_KEY,
  });
}

function extractText(content: unknown): string {
  if (typeof content === "string") return content;
  return JSON.stringify(content);
}

function tryParseJson<T>(text: string): T | null {
  // Models sometimes wrap JSON in ```json fences. Strip them, then fall back to
  // grabbing the first {...} or [...] block if there's surrounding prose.
  const cleaned = text
    .replace(/```json\s*/gi, "")
    .replace(/```\s*/g, "")
    .trim();
  try {
    return JSON.parse(cleaned) as T;
  } catch {
    const match = cleaned.match(/[[{][\s\S]*[\]}]/);
    if (match) {
      try {
        return JSON.parse(match[0]) as T;
      } catch {
        return null;
      }
    }
    return null;
  }
}

function clamp01(n: unknown): number {
  const x = typeof n === "number" ? n : Number(n);
  if (!Number.isFinite(x)) return 0;
  return Math.max(0, Math.min(1, x));
}

// ─── Steps 2 & 4 combined: evaluate + refine in a single call ────────────────
//
// The retrieval evaluator (scoring) and knowledge refinement (strip extraction)
// both need every chunk in context, so we do them in ONE batched call instead
// of one scoring call + N per-chunk refinement calls. This collapses the whole
// refinement round-trip layer — a big latency win — while still producing the
// CRAG score AND the decompose-recompose "knowledge strip" per chunk.

const EVAL_PROMPT = `You are a strict retrieval evaluator for a closed-document QA system. For each numbered chunk below, do two things:

1. Score its relevance to the question in [0, 1]:
   - 0.9-1.0  directly answers the question or contains the key fact.
   - 0.6-0.8  on-topic and partially helpful (context, related facts).
   - 0.3-0.5  only loosely related; might help a little.
   - 0.0-0.2  off-topic or no usable information.
   Be calibrated and skeptical — don't give high scores to chunks that merely share a keyword.

2. Extract the "strip": copy out VERBATIM only the sentences/phrases in that chunk that help answer the question. If the chunk is irrelevant, use an empty string.

Question:
{question}

Chunks (numbered):
{chunks}

Return JSON ONLY, an array in the same order as the chunks:
{"results": [{"score": 0.9, "strip": "relevant verbatim text"}, {"score": 0.1, "strip": ""}]}`;

export async function evaluateChunks(
  question: string,
  chunks: Document[],
): Promise<ScoredChunk[]> {
  if (chunks.length === 0) return [];

  const chunksText = chunks
    .map((c, i) => `[${i + 1}]\n${c.pageContent}`)
    .join("\n\n---\n\n");
  const prompt = EVAL_PROMPT.replace("{question}", question).replace(
    "{chunks}",
    chunksText,
  );

  const llm = makeGrader(0);
  const resp = await llm.invoke([["human", prompt]]);
  const parsed = tryParseJson<{
    results?: { score?: unknown; strip?: unknown }[];
  }>(extractText(resp.content));
  const results = parsed?.results;

  if (Array.isArray(results) && results.length === chunks.length) {
    return chunks.map((chunk, i) => {
      const score = clamp01(results[i]?.score);
      const strip =
        typeof results[i]?.strip === "string"
          ? (results[i].strip as string).trim()
          : "";
      // Use the refined strip when the model extracted one; otherwise keep the
      // original chunk text (don't lose content on a sparse extraction).
      const refined =
        strip.length > 0
          ? ({ pageContent: strip, metadata: chunk.metadata } as Document)
          : chunk;
      return { chunk: refined, score };
    });
  }

  // If evaluation fails to parse, fall back to a neutral score with the raw
  // chunk so it passes through as AMBIGUOUS rather than being dropped.
  return chunks.map((chunk) => ({ chunk, score: 0.5 }));
}

// Map the evaluator's top score onto a CRAG action.
export function decideAction(scored: ScoredChunk[]): CragAction {
  if (scored.length === 0) return "INCORRECT";
  const top = Math.max(...scored.map((s) => s.score));
  if (top >= UPPER_THRESHOLD) return "CORRECT";
  if (top <= LOWER_THRESHOLD) return "INCORRECT";
  return "AMBIGUOUS";
}

// ─── Corrective action: query rewriting ──────────────────────────────────────

const REWRITE_PROMPT = `The following question returned no relevant results from a vector search over a document. Rewrite it to use different phrasing, synonyms, or a more general formulation that might better match how the document phrases things. Keep the same intent.

Output ONLY the rewritten question, no preamble, no quotes.

Original question: {question}`;

export async function rewriteQuery(question: string): Promise<string> {
  const llm = makeGrader(0.3);
  const resp = await llm.invoke([
    ["human", REWRITE_PROMPT.replace("{question}", question)],
  ]);
  const text = extractText(resp.content).trim();
  // Strip surrounding quotes the model sometimes adds.
  return text.replace(/^["']+|["']+$/g, "").trim();
}
