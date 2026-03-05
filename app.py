"""
app.py — Streamlit chat interface for Kickr Technologies AI Chatbot.

Features:
- Modern dark-themed chat UI with company branding
- Chat-style message bubbles (user & assistant)
- Persistent chat history within session
- Loading spinner during response generation
- Clear chat button
- Unique session ID per user

Run:
    streamlit run app.py
"""

import os
# Disable TensorFlow to avoid Keras 3 compatibility issues
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import uuid
import streamlit as st
from rag_pipeline import get_response, clear_memory

# ── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Kickr Technologies — AI Assistant",
    page_icon="🚀",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS for Premium Dark Theme ────────────────────────────────────────
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global Styles */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header Section */
    .header-container {
        text-align: center;
        padding: 1.5rem 0 1rem 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 1.5rem;
    }

    .header-container img {
        width: 80px;
        height: 80px;
        border-radius: 16px;
        margin-bottom: 0.5rem;
    }

    .header-title {
        font-size: 1.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #0066FF, #00CCFF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -0.5px;
    }

    .header-subtitle {
        font-size: 0.9rem;
        color: rgba(255, 255, 255, 0.5);
        margin-top: 0.25rem;
    }

    /* Chat Messages */
    .stChatMessage {
        border-radius: 12px !important;
        margin-bottom: 0.5rem !important;
    }

    /* Welcome Card */
    .welcome-card {
        background: linear-gradient(135deg, rgba(0, 102, 255, 0.1), rgba(0, 204, 255, 0.05));
        border: 1px solid rgba(0, 102, 255, 0.2);
        border-radius: 16px;
        padding: 1.5rem;
        margin: 1rem 0;
    }

    .welcome-card h3 {
        color: #00CCFF;
        margin-bottom: 0.5rem;
        font-weight: 600;
    }

    .welcome-card p {
        color: rgba(255, 255, 255, 0.7);
        font-size: 0.9rem;
        line-height: 1.5;
    }

    .suggestion-chip {
        display: inline-block;
        background: rgba(0, 102, 255, 0.15);
        border: 1px solid rgba(0, 102, 255, 0.3);
        border-radius: 20px;
        padding: 0.4rem 1rem;
        margin: 0.25rem;
        font-size: 0.82rem;
        color: #80BFFF;
        cursor: pointer;
        transition: all 0.2s ease;
    }

    .suggestion-chip:hover {
        background: rgba(0, 102, 255, 0.25);
        border-color: rgba(0, 102, 255, 0.5);
    }

    /* Footer */
    .footer {
        text-align: center;
        padding: 1rem 0;
        color: rgba(255, 255, 255, 0.3);
        font-size: 0.75rem;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        margin-top: 2rem;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Sidebar styling */
    .sidebar-info {
        background: rgba(0, 102, 255, 0.08);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
    }

    .sidebar-info h4 {
        color: #00CCFF;
        margin-bottom: 0.5rem;
    }

    .sidebar-info p {
        font-size: 0.85rem;
        color: rgba(255, 255, 255, 0.6);
    }
</style>
""", unsafe_allow_html=True)


# ── Session State Initialization ─────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-info">
        <h4>🚀 Kickr Technologies</h4>
        <p>AI-powered company assistant. Ask me anything about Kickr Technologies!</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 💡 What can I help with?")
    st.markdown("""
    - 🏢 Company information
    - 🛠️ Services & products
    - 💼 Careers & hiring
    - 📋 Company policies
    - 📍 Contact & location
    """)

    st.divider()

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        clear_memory(st.session_state.session_id)
        st.rerun()




# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-container">
    <p style="font-size: 3rem; margin: 0;">🚀</p>
    <h1 class="header-title">Kickr Technologies</h1>
    <p class="header-subtitle">AI-Powered Company Assistant</p>
</div>
""", unsafe_allow_html=True)


# ── Welcome Message (shown when chat is empty) ──────────────────────────────
if not st.session_state.messages:
    st.markdown("""
    <div class="welcome-card">
        <h3>👋 Welcome!</h3>
        <p>
            I'm the Kickr Technologies AI assistant. I can help you with information about
            our company, services, products, careers, and policies. Try asking me something!
        </p>
        <div style="margin-top: 1rem;">
            <span class="suggestion-chip">What services does Kickr provide?</span>
            <span class="suggestion-chip">How can I apply for a job?</span>
            <span class="suggestion-chip">Where is Kickr located?</span>
            <span class="suggestion-chip">What technologies does Kickr use?</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── Display Chat History ─────────────────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="🧑‍💻" if message["role"] == "user" else "🚀"):
        st.markdown(message["content"])


# ── Chat Input ───────────────────────────────────────────────────────────────
if user_input := st.chat_input("Ask about Kickr Technologies..."):
    # Display user message
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(user_input)

    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Generate response with loading spinner
    with st.chat_message("assistant", avatar="🚀"):
        with st.spinner("Thinking..."):
            response = get_response(user_input, st.session_state.session_id)
        st.markdown(response)

    # Add assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": response})


# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Kickr Technologies AI Assistant<br>
    © 2025 Kickr Technologies. All rights reserved.
</div>
""", unsafe_allow_html=True)
