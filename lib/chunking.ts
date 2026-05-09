import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import type { Document } from "@langchain/core/documents";

// Chunking strategy: RecursiveCharacterTextSplitter
//
// Why: it tries paragraph → line → sentence → word boundaries in order, so
// chunks rarely split mid-sentence. Works well for prose, code, and PDFs alike.
//
// chunkSize 1000 chars (~250 tokens) is small enough that 3–5 chunks fit
// comfortably under the model's context window, large enough to preserve
// surrounding sentences. 200-char overlap keeps facts that straddle a
// boundary retrievable from either side.
export const CHUNK_SIZE = 1000;
export const CHUNK_OVERLAP = 200;

export async function chunkDocuments(docs: Document[]): Promise<Document[]> {
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: CHUNK_SIZE,
    chunkOverlap: CHUNK_OVERLAP,
  });
  return splitter.splitDocuments(docs);
}
