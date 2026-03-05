"""
ingest_data.py — Document ingestion and vector store creation for Kickr Chatbot.

This script:
1. Loads all company documents from the data/ directory (Markdown & Text)
2. Splits them into chunks using RecursiveCharacterTextSplitter
3. Generates embeddings using a free HuggingFace model
4. Stores the embeddings in a FAISS vector database on disk

Run this script once (or whenever documents change):
    python ingest_data.py
"""

import os
import sys

# Disable TensorFlow to avoid Keras 3 compatibility issues
# (we only need PyTorch for sentence-transformers)
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
# ── Configuration Constants ────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
VECTORSTORE_DIR = os.path.join(os.path.dirname(__file__), "vectorstore")
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def load_documents(data_dir: str):
    """
    Load all Markdown (.md) and Text (.txt) files from the data directory.
    Returns a list of LangChain Document objects.
    """
    documents = []

    # Load Markdown files
    md_loader = DirectoryLoader(
        data_dir,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents.extend(md_loader.load())

    # Load Text files (if any)
    txt_loader = DirectoryLoader(
        data_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents.extend(txt_loader.load())

    print(f"✅ Loaded {len(documents)} document(s) from '{data_dir}'")
    return documents


def split_documents(documents, chunk_size: int, chunk_overlap: int):
    """
    Split documents into smaller chunks for better retrieval accuracy.
    Uses RecursiveCharacterTextSplitter which tries to split on natural
    boundaries (paragraphs, sentences, words) before falling back to
    character-level splitting.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Split into {len(chunks)} chunk(s) (size={chunk_size}, overlap={chunk_overlap})")
    return chunks


def create_vector_store(chunks, embedding_model_name: str, vectorstore_dir: str):
    """
    Generate embeddings for all chunks and store them in a FAISS vector database.
    The vector store is persisted to disk for later use by the RAG pipeline.
    """
    print(f"⏳ Loading embedding model '{embedding_model_name}' (first run may download the model)...")
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

    print("⏳ Creating FAISS vector store...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Persist to disk
    os.makedirs(vectorstore_dir, exist_ok=True)
    vectorstore.save_local(vectorstore_dir)
    print(f"✅ Vector store saved to '{vectorstore_dir}'")

    return vectorstore


def main():
    """Main ingestion pipeline."""
    print("=" * 60)
    print("  Kickr Technologies — Document Ingestion Pipeline")
    print("=" * 60)

    # Step 1: Check that data directory exists and has files
    if not os.path.exists(DATA_DIR):
        print(f"❌ Data directory '{DATA_DIR}' not found. Please create it and add company documents.")
        sys.exit(1)

    # Step 2: Load documents
    documents = load_documents(DATA_DIR)
    if not documents:
        print("❌ No documents found. Add .md or .txt files to the data/ directory.")
        sys.exit(1)

    # Step 3: Split into chunks
    chunks = split_documents(documents, CHUNK_SIZE, CHUNK_OVERLAP)

    # Step 4: Create and persist vector store
    create_vector_store(chunks, EMBEDDING_MODEL_NAME, VECTORSTORE_DIR)

    print("=" * 60)
    print("  ✅ Ingestion complete! You can now run the chatbot.")
    print("=" * 60)


if __name__ == "__main__":
    main()
