import { QdrantVectorStore } from "@langchain/qdrant";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { QdrantClient } from "@qdrant/js-client-rest";
import type { Document } from "@langchain/core/documents";

const QDRANT_URL = process.env.QDRANT_URL!;
const QDRANT_API_KEY = process.env.QDRANT_API_KEY;
const COLLECTION = process.env.QDRANT_COLLECTION || "notebooklm";

if (!QDRANT_URL) {
  // eslint-disable-next-line no-console
  console.warn("[vectorStore] QDRANT_URL is not set");
}

function makeEmbeddings() {
  // text-embedding-004 was deprecated in Nov 2025. gemini-embedding-001
  // is the current GA model — 3072-dim output by default.
  return new GoogleGenerativeAIEmbeddings({
    model: "gemini-embedding-001",
    apiKey: process.env.GOOGLE_API_KEY,
  });
}

function makeClient() {
  return new QdrantClient({ url: QDRANT_URL, apiKey: QDRANT_API_KEY });
}

// Qdrant requires a payload index on any field used in a filter. Without
// this, similaritySearch with a filter on metadata.documentId returns
// 400 "Index required but not found".
async function ensureDocumentIdIndex() {
  const client = makeClient();
  try {
    await client.createPayloadIndex(COLLECTION, {
      field_name: "metadata.documentId",
      field_schema: "keyword",
      wait: true,
    });
  } catch (err) {
    // 4xx if the index already exists — that's the success case on re-runs.
    const status = (err as { status?: number })?.status;
    if (status && status >= 400 && status < 500) return;
    throw err;
  }
}

export async function indexDocuments(docs: Document[]) {
  const embeddings = makeEmbeddings();
  await QdrantVectorStore.fromDocuments(docs, embeddings, {
    url: QDRANT_URL,
    apiKey: QDRANT_API_KEY,
    collectionName: COLLECTION,
  });
  await ensureDocumentIdIndex();
}

export async function retrieve(query: string, documentId: string, k = 4) {
  const embeddings = makeEmbeddings();
  const store = await QdrantVectorStore.fromExistingCollection(embeddings, {
    url: QDRANT_URL,
    apiKey: QDRANT_API_KEY,
    collectionName: COLLECTION,
  });

  // Filter by documentId so chat only retrieves chunks from the uploaded file.
  const filter = {
    must: [{ key: "metadata.documentId", match: { value: documentId } }],
  };

  return store.similaritySearch(query, k, filter);
}
