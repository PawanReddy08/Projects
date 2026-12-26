from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel
)


def create_rag_chain(pdf_paths, db_path):

    # 1. Load all uploaded PDFs
    print("Loading PDFs...")

    all_pages = []

    for pdf_path in pdf_paths:

        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        # Preserve original PDF filename in metadata
        for page in pages:
            page.metadata["source"] = pdf_path.name

        all_pages.extend(pages)

        print(f"Loaded: {pdf_path.name} ({len(pages)} pages)")

    print(f"Total pages loaded: {len(all_pages)}")

    # 2. Split all documents into chunks
    print("Splitting documents...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(all_pages)

    print(f"Total chunks created: {len(chunks)}")

    # 3. Load embedding model
    print("Loading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 4. Create vector database
    print("Connecting to ChromaDB...")

    vector_db = Chroma(
        collection_name="multi_pdf_collection",
        embedding_function=embeddings,
        persist_directory=str(db_path)
    )

    # This database directory is fresh for each processing session
    if vector_db._collection.count() == 0:

        print("Generating embeddings...")

        vector_db.add_documents(chunks)

        print("All PDF documents stored successfully!")

    # 5. Create retriever
    retriever = vector_db.as_retriever(
        search_kwargs={"k": 3}
    )

    def format_docs(docs):
        return "\n\n".join(
            doc.page_content for doc in docs
        )

    # 6. Connect local LLM
    print("Loading local LLM...")

    llm = ChatOllama(
        model="llama3.2:3b",
        temperature=0
    )

    # 7. Create prompt
    template = """
    You are a helpful question-answering assistant.

    Answer using ONLY the provided context.

    Context:
    {context}

    Question:
    {question}

    Instructions:
    1. Give accurate and clear answers.
    2. Do not make up information.
    3. If the answer is not available in the context,
       say "I don't know based on the provided documents."
    4. Keep your answer relevant to the question.
    """

    prompt = PromptTemplate.from_template(template)

    # 8. Create RAG chain with source documents
    chain = (
        RunnableParallel(
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough(),
                "sources": retriever
            }
        )
        | RunnablePassthrough.assign(
            answer=prompt | llm | StrOutputParser()
        )
    )

    return chain
