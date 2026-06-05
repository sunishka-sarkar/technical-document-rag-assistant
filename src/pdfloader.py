from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_and_chunk_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    for doc in documents:
        doc.metadata["file_name"] = pdf_path.split("\\")[-1]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    return chunks