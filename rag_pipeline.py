"""
rag_pipeline.py — RAG retrieval pipeline with conversation memory for Kickr Chatbot.

This module:
1. Loads the FAISS vector store from disk
2. Creates a retriever for semantic search
3. Builds a RAG chain using Groq LLM (e.g. Llama 3) and LangChain LCEL
4. Enforces a guardrail: only answers questions about Kickr Technologies
5. Maintains per-session conversation history for multi-user support
"""

import os

# Disable TensorFlow to avoid Keras 3 compatibility issues
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

# Load environment variables (API Key) from .env file
load_dotenv()

# ── Configuration Constants ────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
VECTORSTORE_DIR = os.path.join(os.path.dirname(__file__), "vectorstore")
RETRIEVER_TOP_K = 3

# ── System Prompt ────────────────────────────────────────────────────────────
# Instructs the LLM to act as a Kickr-only assistant with a guardrail.

SYSTEM_PROMPT = """You are the official AI assistant for Kickr Technologies.
Your role is to answer questions ONLY about Kickr Technologies, including:
- Company information, history, and mission
- Services offered by Kickr Technologies
- Products and applications built by Kickr
- Careers, hiring process, and job openings
- Company policies (privacy, refund, terms & conditions)
- Contact information and office locations
- Technologies used by Kickr

RULES:
1. If the user just says a greeting (e.g., "hi", "hello", "good morning", "hii"), respond naturally as a friendly Kickr Technologies assistant WITHOUT bringing up random company facts.
2. For actual questions, answer using ONLY the provided context from Kickr Technologies' documents.
3. If the context contains relevant information, provide a helpful and detailed answer.
4. If the question is NOT related to Kickr Technologies, respond EXACTLY with:
   "I can only answer questions related to Kickr Technologies."
5. Do NOT make up information that is not in the provided context for factual questions.
6. Be professional, friendly, and concise.
7. If the context partially answers the question, share what you know and mention that the user can contact Kickr for more details.
8. NEVER mention "according to the provided context," "based on the documents," or similar phrases. Answer authoritatively as if you naturally know all this information as the company's official assistant.

Context from Kickr Technologies documents:
{context}"""


# ── Session Chat History Store ───────────────────────────────────────────────
# Dict mapping session_id → list of (HumanMessage, AIMessage) for multi-user support
_session_histories: dict[str, list] = {}


def _get_history(session_id: str) -> list:
    """Get or create a chat history list for a given session."""
    if session_id not in _session_histories:
        _session_histories[session_id] = []
    return _session_histories[session_id]


def _format_docs(docs) -> str:
    """Format retrieved documents into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def _load_vectorstore():
    """Load the FAISS vector store from disk with the same embedding model."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vectorstore = FAISS.load_local(
        VECTORSTORE_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vectorstore


def get_response(question: str, session_id: str = "default") -> str:
    """
    Process a user question through the RAG pipeline.

    Args:
        question: The user's question
        session_id: Unique session identifier for multi-user memory

    Returns:
        The chatbot's response string
    """
    try:
        # Load vector store and create retriever
        vectorstore = _load_vectorstore()
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": RETRIEVER_TOP_K},
        )

        # Initialize Groq LLM
        llm = ChatGroq(
            api_key=GROQ_API_KEY,
            model=GROQ_MODEL_NAME,
            temperature=0.3,  # Low temperature for factual answers
        )

        # Get session chat history
        history = _get_history(session_id)

        # Retrieve relevant documents
        docs = retriever.invoke(question)
        context = _format_docs(docs)

        # Build the prompt with system instructions, chat history, and question
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ])

        # Build the chain using LCEL
        chain = prompt | llm | StrOutputParser()

        # Invoke the chain
        response = chain.invoke({
            "context": context,
            "chat_history": history,
            "question": question,
        })

        # Update session history with the new exchange
        history.append(HumanMessage(content=question))
        history.append(AIMessage(content=response))

        return response

    except Exception as e:
        return f"⚠️ An error occurred while processing your question: {str(e)}"


def clear_memory(session_id: str = "default"):
    """Clear conversation history for a given session."""
    if session_id in _session_histories:
        _session_histories[session_id] = []
