from src.pdfloader import load_and_chunk_pdf

pdf_path = "data/pdfs/sample.pdf"

chunks = load_and_chunk_pdf(pdf_path)

print(f"Total Chunks: {len(chunks)}")

print("\nFirst Chunk:\n")
print(chunks[0].page_content[:500])