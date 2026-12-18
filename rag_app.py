import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF RAG Assistant")
st.caption("Upload multiple PDFs and ask questions across all documents.")


# ==========================================
# 2. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("OpenAI API key not found. Please check your .env file.")
    st.stop()


# ==========================================
# 3. INITIALIZE SESSION STATE
# ==========================================

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []


# ==========================================
# 4. INITIALIZE MODELS
# ==========================================

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=api_key
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=api_key
)


# ==========================================
# 5. PDF UPLOAD
# ==========================================

st.subheader("📂 Upload PDF Documents")

uploaded_files = st.file_uploader(
    "Upload multiple PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


# ==========================================
# 6. LOAD AND EXTRACT PDF CONTENT
# ==========================================

if st.button("Build Knowledge Base", type="primary"):

    if not uploaded_files:
        st.warning("Please upload at least one PDF.")

    else:

        all_documents = []

        with st.spinner("Reading PDF documents..."):

            for uploaded_file in uploaded_files:

                temp_path = None

                try:
                    # Save uploaded PDF temporarily
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(uploaded_file.getvalue())
                        temp_path = temp_file.name

                    # Extract PDF pages
                    loader = PyPDFLoader(temp_path)

                    documents = loader.load()

                    # Preserve original filename
                    for doc in documents:
                        doc.metadata["source"] = uploaded_file.name

                    all_documents.extend(documents)

                finally:
                    if temp_path and os.path.exists(temp_path):
                        os.remove(temp_path)

        # ==================================
        # 7. SPLIT DOCUMENTS INTO CHUNKS
        # ==================================

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )

        chunks = text_splitter.split_documents(
            all_documents
        )

        if not chunks:
            st.error("No readable text found in the uploaded PDFs.")
            st.stop()

        # ==================================
        # 8. CREATE FAISS VECTOR DATABASE
        # ==================================

        with st.spinner("Generating embeddings and indexing documents..."):

            vector_store = FAISS.from_documents(
                documents=chunks,
                embedding=embeddings
            )

            st.session_state.vector_store = vector_store

            st.session_state.chunk_count = len(chunks)

            st.session_state.indexed_files = [
                file.name for file in uploaded_files
            ]

        # ==================================
        # 9. DISPLAY INDEXING INFORMATION
        # ==================================

        st.success("Knowledge base created successfully!")

        col1, col2 = st.columns(2)

        col1.metric(
            "Total PDF Files",
            len(uploaded_files)
        )

        col2.metric(
            "Total Chunks Indexed",
            len(chunks)
        )


# ==========================================
# 10. CREATE RAG PROMPT
# ==========================================

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a helpful PDF document assistant.

        Answer the user's question using ONLY the
        information available in the provided context.

        If the answer is not available in the context,
        clearly say that the information was not found
        in the uploaded documents.

        Do not make up information.

        Context:
        {context}
        """
    ),
    (
        "human",
        "{question}"
    )
])


# ==========================================
# 11. CREATE LANGCHAIN CHAIN
# ==========================================

chain = prompt | llm | StrOutputParser()


# ==========================================
# 12. ASK QUESTIONS
# ==========================================

st.divider()

st.subheader("💬 Ask Questions Across Your PDFs")

if st.session_state.vector_store is None:

    st.info("Please upload PDFs and build the knowledge base first.")

else:

    st.write("Indexed files:", ", ".join(
        st.session_state.indexed_files
    ))

    question = st.text_input(
        "Enter your question",
        placeholder="Ask something about your uploaded PDFs..."
    )

    if st.button("Get Answer"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner("Searching documents and generating answer..."):

                # Retrieve relevant chunks
                retrieved_docs = (
                    st.session_state.vector_store.similarity_search(
                        question,
                        k=4
                    )
                )

                # Prepare context
                context = "\n\n".join(
                    [
                        f"""
                        Source: {doc.metadata.get('source', 'Unknown')}
                        Page: {doc.metadata.get('page', 0) + 1}

                        Content:
                        {doc.page_content}
                        """
                        for doc in retrieved_docs
                    ]
                )

                # Generate answer
                response = chain.invoke({
                    "question": question,
                    "context": context
                })

            # ==================================
            # 13. DISPLAY ANSWER
            # ==================================

            st.markdown("### 📝 Answer")

            st.write(response)

            # ==================================
            # 14. DISPLAY SOURCES
            # ==================================

            st.markdown("### 📖 Sources")

            seen_sources = set()

            for doc in retrieved_docs:

                filename = doc.metadata.get(
                    "source",
                    "Unknown"
                )

                page_number = doc.metadata.get(
                    "page",
                    0
                ) + 1

                source_key = (filename, page_number)

                if source_key not in seen_sources:

                    seen_sources.add(source_key)

                    st.info(
                        f"📄 File: {filename} | Page: {page_number}"
                    )