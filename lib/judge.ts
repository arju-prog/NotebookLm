import { ChatGroq } from "@langchain/groq";
import type { Document } from "@langchain/core/documents";

// LLM-as-judge over the *generated* answer.
//
// CRAG corrects the retrieval. This module closes the loop on generation: after
// the model writes an answer, a separate judge evaluates it against the
// retrieved context along three axes —
//
//   faithfulness — is every claim in the answer supported by the context?
//                  (the anti-hallucination check; this is the one we gate on)
//   relevance    — does the answer actually address the question?
//   completeness — does it use the available context, or leave facts on the
//                  table?
//
// If faithfulness is below the bar, the caller regenerates once with the
// judge's feedback folded into a stricter prompt. Using a distinct judge call
// (rather than asking the generator to self-grade) keeps the evaluation
// independent of the thing being evaluated.

const JUDGE_MODEL = "llama-3.3-70b-versatile";

// An answer must clear this faithfulness score to be returned as-is. Below it,
// the answer is treated as insufficiently grounded and regenerated once.
export const FAITHFULNESS_BAR = 0.7;

export type Verdict = {
  faithfulness: number; // [0,1] — fraction of claims grounded in context
  relevance: number; // [0,1] — does it answer the question
  completeness: number; // [0,1] — does it use the available context
  hallucinated: boolean; // true if any claim is unsupported by context
  feedback: string; // short note used to steer regeneration
};

function extractText(content: unknown): string {
  if (typeof content === "string") return content;
  return JSON.stringify(content);
}

function tryParseJson<T>(text: string): T | null {
  const cleaned = text
    .replace(/```json\s*/gi, "")
    .replace(/```\s*/g, "")
    .trim();
  try {
    return JSON.parse(cleaned) as T;
  } catch {
    const match = cleaned.match(/\{[\s\S]*\}/);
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

const JUDGE_PROMPT = `You are a meticulous QA evaluator. You are given the CONTEXT excerpts that were retrieved from a document, the QUESTION the user asked, and the ANSWER a RAG system produced from that context.

Evaluate the ANSWER strictly against the CONTEXT only. The CONTEXT is the sole source of truth — outside knowledge does not count as support.

Score each axis in [0, 1]:
- faithfulness: the fraction of factual claims in the answer that are directly supported by the context. An answer that correctly says the information is not in the document is fully faithful (1.0).
- relevance: how well the answer addresses the question asked.
- completeness: whether the answer uses the relevant information available in the context (penalize only if it ignores clearly relevant facts).

Also set:
- hallucinated: true if the answer states any fact that is NOT supported by the context.
- feedback: one sentence of concrete, actionable guidance for improving the answer (what to fix). If the answer is good, say "ok".

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
{answer}

Return JSON ONLY in this exact shape:
{"faithfulness": 0.0, "relevance": 0.0, "completeness": 0.0, "hallucinated": false, "feedback": "..."}`;

export async function judgeAnswer(
  question: string,
  answer: string,
  context: Document[],
): Promise<Verdict> {
  const contextText = context
    .map((c, i) => {
      const page = c.metadata?.pageNumber;
      const header = page ? `[${i + 1}, page ${page}]` : `[${i + 1}]`;
      return `${header}\n${c.pageContent}`;
    })
    .join("\n\n---\n\n");

  const prompt = JUDGE_PROMPT.replace("{context}", contextText)
    .replace("{question}", question)
    .replace("{answer}", answer);

  const llm = new ChatGroq({
    model: JUDGE_MODEL,
    temperature: 0,
    apiKey: process.env.GROQ_API_KEY,
  });

  const resp = await llm.invoke([["human", prompt]]);
  const parsed = tryParseJson<Partial<Verdict>>(extractText(resp.content));

  if (!parsed) {
    // If the judge's output won't parse, fail open: assume the answer is fine
    // rather than triggering a pointless regeneration on a parsing glitch.
    return {
      faithfulness: 1,
      relevance: 1,
      completeness: 1,
      hallucinated: false,
      feedback: "judge output unparseable; passed through",
    };
  }

  return {
    faithfulness: clamp01(parsed.faithfulness),
    relevance: clamp01(parsed.relevance),
    completeness: clamp01(parsed.completeness),
    hallucinated: parsed.hallucinated === true,
    feedback: (parsed.feedback ?? "").toString().trim() || "ok",
  };
}

// Whether an answer needs to be regenerated based on the judge's verdict.
export function answerNeedsRetry(v: Verdict): boolean {
  return v.hallucinated || v.faithfulness < FAITHFULNESS_BAR;
}
