import os
import time
import streamlit as st

from src.document_processor import process_multiple_pdfs
from src.ragchain import generate_answer


def load_css():
    with open("styles.css") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )


st.set_page_config(
    page_title="Technical Document RAG Assistant",
    page_icon="📄",
    layout="wide"
)

load_css()


# --------------------------------------------------
# Session State
# --------------------------------------------------

if "processed" not in st.session_state:
    st.session_state.processed = False

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

if "messages" not in st.session_state:
    st.session_state.messages = []

if "retrieved_chunks" not in st.session_state:
    st.session_state.retrieved_chunks = 0

if "response_time" not in st.session_state:
    st.session_state.response_time = 0

if "document_count" not in st.session_state:
    st.session_state.document_count = 0



# --------------------------------------------------
# Header
# --------------------------------------------------
st.markdown(
    """
    <div class="main-title">
        <h1>📄 Technical Document RAG Assistant</h1>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Hybrid Retrieval • FAISS + BM25 • Source Grounded Answers • Llama 3.1
    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# Upload Section
# --------------------------------------------------

st.markdown("### Upload Technical PDFs")

uploaded_files = st.file_uploader(
    "Upload one or more PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    os.makedirs("data/pdfs", exist_ok=True)

    pdf_paths = []

    for uploaded_file in uploaded_files:

        pdf_path = os.path.join(
            "data/pdfs",
            uploaded_file.name
        )

        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        pdf_paths.append(pdf_path)

    col1, col2 = st.columns([1, 4])

    with col1:

        if st.button(" Process PDFs"):

            with st.spinner(
                "Generating embeddings and building vector store..."
            ):

                chunks = process_multiple_pdfs(
                    pdf_paths
                )

                st.session_state.chunk_count = len(
                    chunks
                )

                st.session_state.document_count = len(
                    uploaded_files
                )

                st.session_state.processed = True

                st.session_state.messages = []

            st.success(
                f"Successfully processed "
                f"{len(uploaded_files)} PDF(s) "
                f"with {len(chunks)} chunks."
            )

# --------------------------------------------------
# Chat Interface
# --------------------------------------------------

if st.session_state.processed:

    question = st.chat_input(
        "Ask a question about the uploaded documents..."
    )

    if question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.spinner(
            "Searching documents..."
        ):

            start_time = time.time()

            result = generate_answer(
                question
            )
            
            st.write(result)

            end_time = time.time()

            st.session_state.response_time = ( f"{end_time - start_time:.3f}")

            st.session_state.retrieved_chunks = (
                result["retrieved_chunks"]
            )
            

            st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"]
            }
        )

#----------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:

    st.markdown("# 🤖 RAG Assistant")

    st.caption(
        "Ask questions across multiple technical PDFs using Hybrid Retrieval."
    )

    st.divider()

    st.markdown("### 📊 Metrics")

    st.metric(
        "Documents",
        st.session_state.get("document_count", 0)
    )

    st.metric(
        "Chunks",
        st.session_state.get("chunk_count", 0)
    )

    st.metric(
        "Retrieved",
        st.session_state.get("retrieved_chunks", 0)
    )

    st.metric(
        "Response Time",
        f"{st.session_state.get('response_time', 0)}s"
    )

    st.divider()

    st.markdown("### ⚙️ Models")

    st.metric(
        "Embeddings",
        "MiniLM"
    )

    st.metric(
        "LLM",
        "Llama 3.1"
    )

# --------------------------------------------------
# Chat History
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        if (
            message["role"] == "assistant"
            and "sources" in message
        ):

            st.markdown(
                "#### 📚 Sources"
            )

            unique_sources = {
                (
                    source["file"],
                    source["page"]
                )
                for source in message["sources"]
            }

            for (
                file_name,
                page
            ) in sorted(unique_sources):

                st.markdown(
                    f"""
                    <div class="source-box">
                        📄 <b>{file_name}</b><br>
                        Page {page}
                    </div>
                    """,
                    unsafe_allow_html=True
                )
# --------------------------------------------------
# Initial Message
# --------------------------------------------------

if not st.session_state.processed:

    st.info(
        " Upload one or more PDFs and click "
        "'Process PDFs' to begin."
    )