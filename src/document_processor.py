import pickle

from src.pdfloader import load_and_chunk_pdf
from src.embeddings import create_vector_store, save_vector_store


def process_multiple_pdfs(pdf_paths):

    all_chunks = []

    for pdf_path in pdf_paths:

        chunks = load_and_chunk_pdf(pdf_path)

        all_chunks.extend(chunks)

    vectorstore = create_vector_store(all_chunks)

    save_vector_store(vectorstore)

    with open(
        "vectorstore/chunks.pkl",
        "wb"
    ) as f:

        pickle.dump(
            all_chunks,
            f
        )

    return all_chunks