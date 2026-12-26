
import streamlit as st
import tempfile
import shutil

from pathlib import Path

from Rag_engine import create_rag_chain


# 1. Page configuration
st.set_page_config(
    page_title="Multi-PDF RAG Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Multi-PDF RAG Chatbot")

st.write(
    "Upload multiple PDFs and ask questions across your documents."
)


# 2. Initialize session state
if "chain" not in st.session_state:
    st.session_state.chain = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "temp_dir" not in st.session_state:
    st.session_state.temp_dir = tempfile.TemporaryDirectory()


# 3. Multiple PDF uploader
uploaded_files = st.file_uploader(
    "Upload your PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)


# 4. Display uploaded files
if uploaded_files:

    st.write("### Uploaded documents")

    for uploaded_file in uploaded_files:
        st.write(f"📄 {uploaded_file.name}")


# 5. Process PDFs
if st.button("Process Documents"):

    if uploaded_files:

        with st.spinner("Processing all PDF documents..."):

            try:

                # Create temporary storage
                base_dir = Path(st.session_state.temp_dir.name)

                # Reset previous database before processing
                db_path = base_dir / "chromadb"

                if db_path.exists():
                    shutil.rmtree(db_path)

                db_path.mkdir(parents=True, exist_ok=True)

                pdf_paths = []

                # Save all uploaded PDFs
                for uploaded_file in uploaded_files:

                    pdf_path = (
                        base_dir / Path(uploaded_file.name).name
                    )

                    pdf_path.write_bytes(
                        uploaded_file.getvalue()
                    )

                    pdf_paths.append(pdf_path)

                # Create RAG chain for all PDFs
                st.session_state.chain = create_rag_chain(
                    pdf_paths,
                    db_path
                )

                # Clear previous chat
                st.session_state.messages = []

                st.success(
                    f"Successfully processed {len(pdf_paths)} PDF(s)!"
                )

            except Exception as e:

                st.session_state.chain = None

                st.error(f"Error processing documents: {e}")

    else:

        st.warning("Please upload at least one PDF.")


# 6. Chat interface
if st.session_state.chain is not None:

    st.subheader("Chat with your documents")

    # Display chat history
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.write(message["content"])

            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("📚 View source references"):

                    for source in message["sources"]:
                        st.write(
                            f"📄 {source['file']} "
                            f"— Page {source['page']}"
                        )

    # User question
    question = st.chat_input(
        "Ask a question about your documents..."
    )

    if question:

        # Display user question
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        # Generate answer
        with st.chat_message("assistant"):

            with st.spinner("Searching all documents..."):

                try:

                    result = st.session_state.chain.invoke(question)

                    answer = result["answer"]

                    # Display answer
                    st.write(answer)

                    # Extract unique file and page combinations
                    sources = set()

                    for doc in result["sources"]:

                        filename = doc.metadata.get(
                            "source", "Unknown document"
                        )

                        page_number = (
                            doc.metadata.get("page", 0) + 1
                        )

                        sources.add((filename, page_number))

                    # Prepare sources for chat history
                    source_list = [
                        {"file": filename, "page": page}
                        for filename, page in sorted(sources)
                    ]

                    # Display source references
                    with st.expander("📚 View source references"):

                        for source in source_list:
                            st.write(
                                f"📄 {source['file']} "
                                f"— Page {source['page']}"
                            )

                    # Save assistant response
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": source_list
                    })

                except Exception as e:

                    st.error(f"Error generating answer: {e}")


else:

    st.info(
        "Upload and process your PDFs to start chatting."
    )
