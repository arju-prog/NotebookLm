# NotebookLM RAG

A minimal Google NotebookLM clone. Upload a PDF or `.txt`, the app chunks it, embeds the chunks, indexes them in Qdrant, and answers your questions using only the retrieved context.

Built for Assignment 03 — Google NotebookLM RAG. Runs entirely on free tiers.

## Stack

- **Next.js 14** (App Router) — single deployable for UI + API routes
- **LangChain.js** — `PDFLoader`, `RecursiveCharacterTextSplitter`, Google embeddings/chat wrappers
- **Google AI Studio (Gemini)** — `gemini-embedding-001` for embeddings (free), `gemini-2.5-flash` for generation (free tier)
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
   ▼  gemini-2.5-flash batch relevance grader → [true, false, true, ...]
   ▼  drop chunks graded irrelevant
   │
   ├── ≥1 chunk kept ───────────────────────────────────────────────┐
   │                                                                 │
   └── 0 chunks kept                                                 │
        │                                                            │
        ▼  gemini-2.5-flash query rewriter                           │
        rewritten query (synonyms / broader phrasing)                │
        │                                                            │
        ▼  similaritySearch + grade again                            │
        │                                                            │
        ├── still 0 ──→ return "I couldn't find that"                │
        │                                                            │
        └── ≥1 kept ──────────────────────────────────────────────────┘
                                                                     │
                                                                     ▼
                                              kept chunks → context block
                                                                     │
                                                  gemini-2.5-flash with
                                                  strict system prompt
                                                                     │
                                                                     ▼
                                              grounded answer + source chunks
                                                + CRAG trace shown in UI
```

### Corrective RAG (CRAG)

Based on [Yan et al., 2024](https://arxiv.org/abs/2401.15884), adapted for a closed-corpus NotebookLM:

1. **Retrieve** `k=6` candidates (more than we'll use, so the grader has room to filter).
2. **Grade** every chunk with `gemini-2.5-flash` in a single batched call → array of booleans.
3. **Filter** down to graded-relevant chunks.
4. **Corrective loop**: if zero chunks were relevant, ask the model to rewrite the question (synonyms / different phrasing / broader formulation), retrieve again, re-grade. One retry max.
5. **Refuse** if both passes still produce no relevant chunks — never hallucinate.
6. **Generate** the answer from only the kept chunks, with a strict system prompt forbidding outside knowledge.

The original CRAG paper falls back to web search on bad retrieval. We can't do that here because the assignment requires answers to come from the uploaded document only — so the corrective action is query rewriting, and the terminal fallback is an explicit refusal.

The trace (`initialRetrieved`, `initialKept`, `rewrittenQuery`, `retryKept`) is returned in the API response and rendered under each answer in the UI for transparency.

Implemented in [lib/crag.ts](lib/crag.ts) and orchestrated in [app/api/chat/route.ts](app/api/chat/route.ts).

### Chunking strategy

`RecursiveCharacterTextSplitter` with `chunkSize=1000` chars (~250 tokens) and `chunkOverlap=200`.

The splitter tries paragraph breaks, then lines, then sentences, then words — so chunks rarely break mid-sentence. The 200-char overlap means facts that straddle a chunk boundary are retrievable from either side. 1000 chars is small enough that 4 retrieved chunks fit comfortably in `gemini-2.5-flash`'s context, and large enough to keep surrounding sentences for context.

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
# fill in GOOGLE_API_KEY, QDRANT_URL, QDRANT_API_KEY

# 3. Run
npm run dev
# open http://localhost:3000
```

You'll need:
- A **Google AI Studio API key** — free, no card. Get one at https://aistudio.google.com/apikey.
- A **Qdrant Cloud** cluster (free tier). Create one at https://cloud.qdrant.io — copy the cluster URL (include `:6333`) and an API key. The collection is auto-created on first upload.

## Deploy to Vercel

1. Push this repo to GitHub.
2. Import it on [vercel.com/new](https://vercel.com/new).
3. Add these env vars in **Project Settings → Environment Variables**:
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
    chat/route.ts       # POST: retrieve → generate
lib/
  chunking.ts           # RecursiveCharacterTextSplitter wrapper
  vectorStore.ts        # Qdrant + Gemini embeddings helpers + payload index
  crag.ts               # batched relevance grader + query rewriter
```
