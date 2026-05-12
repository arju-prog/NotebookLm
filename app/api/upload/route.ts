import { NextRequest, NextResponse } from "next/server";
import { v4 as uuid } from "uuid";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { Document } from "@langchain/core/documents";
import { writeFile, unlink, mkdir } from "fs/promises";
import path from "path";
import os from "os";

import { chunkDocuments } from "@/lib/chunking";
import { indexDocuments } from "@/lib/vectorStore";

export const runtime = "nodejs";
export const maxDuration = 60;

export async function POST(req: NextRequest) {
  try {
    const form = await req.formData();
    const file = form.get("file");

    // Duck-type instead of `instanceof File`: the `File` global only exists in
    // Node 20+, so on Node 18 referencing it throws ReferenceError. A Blob from
    // formData() has arrayBuffer(); an uploaded file also carries a name.
    if (
      !file ||
      typeof file === "string" ||
      typeof (file as Blob).arrayBuffer !== "function"
    ) {
      return NextResponse.json({ error: "No file provided" }, { status: 400 });
    }

    const documentId = uuid();
    const documentName = (file as File).name ?? "upload";
    const isPdf = documentName.toLowerCase().endsWith(".pdf");
    const isTxt = documentName.toLowerCase().endsWith(".txt");

    if (!isPdf && !isTxt) {
      return NextResponse.json(
        { error: "Only .pdf and .txt files are supported" },
        { status: 400 },
      );
    }

    const bytes = Buffer.from(await file.arrayBuffer());

    let rawDocs: Document[];
    if (isPdf) {
      // PDFLoader needs a real path; write to a tmp file, parse, then clean up.
      const tmpDir = path.join(os.tmpdir(), "notebooklm");
      await mkdir(tmpDir, { recursive: true });
      const tmpPath = path.join(tmpDir, `${documentId}.pdf`);
      await writeFile(tmpPath, bytes);
      try {
        const loader = new PDFLoader(tmpPath);
        rawDocs = await loader.load();
      } finally {
        await unlink(tmpPath).catch(() => {});
      }
    } else {
      rawDocs = [
        new Document({
          pageContent: bytes.toString("utf-8"),
          metadata: { source: documentName },
        }),
      ];
    }

    const chunks = await chunkDocuments(rawDocs);

    // Tag every chunk with documentId so retrieval can filter to this upload.
    for (const c of chunks) {
      c.metadata = {
        ...c.metadata,
        documentId,
        documentName,
        pageNumber: c.metadata?.loc?.pageNumber ?? c.metadata?.pageNumber ?? null,
      };
    }

    await indexDocuments(chunks);

    return NextResponse.json({
      documentId,
      documentName,
      chunkCount: chunks.length,
    });
  } catch (err) {
    console.error("[upload] error", err);
    const message = err instanceof Error ? err.message : "Upload failed";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
