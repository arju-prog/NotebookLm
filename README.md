# NotebookLM RAG

A minimal Google NotebookLM clone. Upload a PDF or `.txt`, the app chunks it, embeds the chunks, indexes them in Qdrant, and answers your questions using only the retrieved context.

Built for Assignment 03 — Google NotebookLM RAG. Runs entirely on free tiers.

## Stack

- **Next.js 14** (App Router) — single deployable for UI + API routes
- **LangChain.js** — `PDFLoader`, `RecursiveCharacterTextSplitter`, Google embeddings + Groq chat wrappers
- **Groq** — `llama-3.3-70b-versatile` for all LLM calls (retrieval evaluator, query rewriter, judge, generation). Fast inference with a generous free-tier rate limit.
- **Google AI Studio (Gemini)** — `gemini-embedding-001` for embeddings only (free)
- **Qdrant Cloud** — vector database (free 1 GB cluster)

No credit card required for any of these.

## Corrective RAG pipeline

```
PDF / .txt upload
   │
   ▼  PDFLoader / utf-8 read
raw text + page metadata
   │
   ▼  RecursiveCharacterTextSplitter (chunkSize 1000, overlap 200)
chunks tagged with { documentId, documentName, pageNumber }
   │
   ▼  GoogleGenerativeAIEmbeddings (gemini-embedding-001, 3072 dims)
vectors
   │
   ▼  QdrantVectorStore.fromDocuments + payload index on metadata.documentId
collection "notebooklm" in Qdrant Cloud
   ─────────────────────────────────────────────────────────────────────────
   │  user asks a question
   ▼  similaritySearch(query, k=6, filter=documentId)
6 candidate chunks
   │
   ▼  Groq llama-3.3-70b retrieval evaluator → per-chunk score [0.9, 0.1, 0.55, ...]
   ▼  decide action from top score: CORRECT (≥0.7) / AMBIGUOUS / INCORRECT (≤0.3)
   ▼  keep chunks scoring > 0.3
   │
   ├── ≥1 chunk kept ───────────────────────────────────────────────┐
   │                                                                 │
   └── 0 chunks kept (INCORRECT)                                     │
        │                                                            │
        ▼  Groq llama-3.3-70b query rewriter                           │
        rewritten query (synonyms / broader phrasing)                │
        │                                                            │
        ▼  similaritySearch + score again                            │
        │                                                            │
        ├── still 0 ──→ return "I couldn't find that"                │
        │                                                            │
        └── ≥1 kept ──────────────────────────────────────────────────┘
                                                                     │
                                                                     ▼
                          knowledge refinement (decompose-recompose):
                          strip each chunk to its relevant sentences
                                                                     │
                                                                     ▼
                                              knowledge strips → context block
                                                                     │
                                                  Groq llama-3.3-70b with
                                                  strict system prompt
                                                                     │
                                                                     ▼
                                                       candidate answer
                                                                     │
                          ▼  LLM-as-judge: faithfulness / relevance / completeness
                          ├── faithful ──→ return answer
                          └── not grounded / hallucinated
                                  ▼  regenerate once with judge feedback, re-judge,
                                     keep the more faithful attempt
                                                                     │
                                                                     ▼
                                              grounded answer + source chunks
                                                + full CRAG/judge trace shown in UI
```

### Corrective RAG (CRAG)

Based on [Yan et al., 2024](https://arxiv.org/abs/2401.15884), adapted for a closed-corpus NotebookLM. Unlike a naive binary grader, this follows the paper more closely with a **scoring retrieval evaluator**, **three-way action decision**, and **knowledge refinement**:

1. **Retrieve** `k=6` candidates (more than we'll use, so the evaluator has room to filter).
2. **Evaluate** every chunk with a Groq `llama-3.3-70b-versatile` retrieval evaluator that emits a calibrated relevance score in `[0,1]` (not just true/false).
3. **Decide an action** from the top score, as in the paper:
   - `CORRECT` (top ≥ 0.7) — confidently relevant chunks exist.
   - `AMBIGUOUS` (in between) — weakly relevant; keep what clears the noise floor.
   - `INCORRECT` (top ≤ 0.3) — nothing relevant; trigger the corrective action.
4. **Filter** to chunks scoring above the `0.3` noise floor.
5. **Corrective action**: on `INCORRECT`, rewrite the question (synonyms / broader phrasing), retrieve again, re-score. One retry max. (The paper does web search here; we're a closed corpus, so the corrective action is query rewriting and the terminal fallback is an explicit refusal.)
6. **Knowledge refinement** (decompose-then-recompose): each kept chunk is reduced to only the sentences relevant to the question — "knowledge strips" — so noise inside long chunks doesn't reach the generator.
7. **Generate** the answer from only the refined strips, with a strict system prompt forbidding outside knowledge.

### LLM-as-judge (generation correction)

CRAG corrects *retrieval*. To also correct *generation*, every answer is graded by a separate LLM-as-judge ([lib/judge.ts](lib/judge.ts)) before it's returned:

- **faithfulness** — fraction of the answer's claims actually supported by the context (the anti-hallucination axis we gate on).
- **relevance** — does the answer address the question?
- **completeness** — does it use the relevant facts available in the context?

If the answer is flagged as hallucinated or scores below the faithfulness bar (`0.7`), it's **regenerated once** with the judge's feedback folded into a stricter prompt, re-judged, and the more faithful of the two attempts is kept. Using an independent judge call (rather than asking the generator to self-grade) keeps the evaluation independent of the thing being evaluated.

The full trace — per-pass scores, the chosen action, query rewrites, refinement counts, and the judge's verdict — is returned in the API response and rendered under each answer in the UI for transparency.

Implemented in [lib/crag.ts](lib/crag.ts) (retrieval evaluator, refinement, rewriter) and [lib/judge.ts](lib/judge.ts) (answer judge), orchestrated in [app/api/chat/route.ts](app/api/chat/route.ts).

### Chunking strategy

`RecursiveCharacterTextSplitter` with `chunkSize=1000` chars (~250 tokens) and `chunkOverlap=200`.

The splitter tries paragraph breaks, then lines, then sentences, then words — so chunks rarely break mid-sentence. The 200-char overlap means facts that straddle a chunk boundary are retrievable from either side. 1000 chars is small enough that 4 retrieved chunks fit comfortably in the LLM context window, and large enough to keep surrounding sentences for context.

Implemented in [lib/chunking.ts](lib/chunking.ts).

### Grounding

The system prompt in [app/api/chat/route.ts](app/api/chat/route.ts) instructs the model to answer only from the supplied context and to say "I couldn't find that in the document" otherwise. Each chunk in the context block is labeled with its page number so the model can cite pages.

### Per-document isolation

Each upload gets a fresh `documentId` (UUID). Chunks are tagged with it on the way into Qdrant. Retrieval applies a `documentId` filter so the chat only sees chunks from the document the user is currently looking at.

## Local setup

```bash
# 1. Install
npm install

# 2. Configure
cp .env.example .env.local
# fill in GROQ_API_KEY, GOOGLE_API_KEY, QDRANT_URL, QDRANT_API_KEY

# 3. Run
npm run dev
# open http://localhost:3000
```

You'll need:
- A **Groq API key** — free. Get one at https://console.groq.com/keys. Used for all LLM calls.
- A **Google AI Studio API key** — free, no card. Get one at https://aistudio.google.com/apikey. Used only for embeddings.
- A **Qdrant Cloud** cluster (free tier). Create one at https://cloud.qdrant.io — copy the cluster URL (include `:6333`) and an API key. The collection is auto-created on first upload.

## Deploy to Vercel

1. Push this repo to GitHub.
2. Import it on [vercel.com/new](https://vercel.com/new).
3. Add these env vars in **Project Settings → Environment Variables**:
   - `GROQ_API_KEY`
   - `GOOGLE_API_KEY`
   - `QDRANT_URL`
   - `QDRANT_API_KEY`
   - `QDRANT_COLLECTION` (set to `notebooklm`)
4. Deploy. Visit the URL.

Both API routes use `export const maxDuration = 60` to allow up to 60s for embedding/indexing large PDFs on Vercel Hobby.

> Vercel's serverless functions have a **4.5 MB request body limit** on Hobby. PDFs larger than ~4 MB will need to be split or uploaded via a different path (e.g., Vercel Blob with a signed URL). For typical assignment-size documents this is not an issue.

## Project layout

```
app/
  page.tsx              # upload + chat UI
  layout.tsx
  globals.css
  api/
    upload/route.ts     # POST: parse → chunk → embed → index
    chat/route.ts       # POST: retrieve → evaluate → refine → generate → judge
lib/
  chunking.ts           # RecursiveCharacterTextSplitter wrapper
  vectorStore.ts        # Qdrant + Google embeddings helpers + payload index
  crag.ts               # retrieval evaluator (scoring) + knowledge refinement + query rewriter
  judge.ts              # LLM-as-judge over the generated answer (faithfulness/relevance/completeness)
```
