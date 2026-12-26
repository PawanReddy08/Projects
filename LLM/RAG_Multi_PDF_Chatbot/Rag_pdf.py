from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

print("Loading PDF...")
loader = PyPDFLoader('TechCorp_Official_Employee_Handbook.pdf')
pages = loader.load()
print(f"Total pages loaded: {len(pages)}")

print("Splitting documents...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = text_splitter.split_documents(pages)
print(f"Total chunks created: {len(chunks)}")

print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Connecting to ChromaDB...")
vector_db = Chroma(
    collection_name="employee_handbook",
    embedding_function=embeddings,
    persist_directory="./chromadb"
)

if vector_db._collection.count() == 0:
    print("Generating embeddings and storing documents...")
    vector_db.add_documents(chunks)
    print("Documents stored successfully!")
else:
    print("Existing vector database loaded!")

retriever = vector_db.as_retriever(
    search_kwargs={"k": 3}
)

def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )

print("Loading local LLM...")
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

template = """
You are a helpful question-answering assistant.
Answer the question using ONLY the provided context.
Context:
{context}
Question:
{question}
Instructions:
1. Give accurate and clear answers.
2. Do not make up information.
3. If the answer is not available in the context,
   say "I don't know based on the provided document."
4. Keep your answer relevant to the question.
"""
prompt = PromptTemplate.from_template(template)
chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)
print("\nRAG PDF SYSTEM READY!")
while True:
    question = input("\nAsk a question (type exit to stop): ")
    if question.lower().strip() == "exit":
        print("Thank you!")
        break
    if not question.strip():
        continue
    print("\nSearching documents...")
    response = chain.invoke(question)
    print("\nAnswer:")
    print(response)