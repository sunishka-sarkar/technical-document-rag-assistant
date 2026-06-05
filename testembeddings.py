from src.pdfloader import load_and_chunk_pdf
from src.embeddings import create_vector_store, save_vector_store

pdf_path = "data/pdfs/sample.pdf"

chunks = load_and_chunk_pdf(pdf_path)

print(f"Chunks loaded: {len(chunks)}")

vectorstore = create_vector_store(chunks)

save_vector_store(vectorstore)

print("FAISS vector store created successfully!")