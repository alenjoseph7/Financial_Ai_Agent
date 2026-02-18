"""
Financial AI Agent - Streamlit UI
Minimalist white + dark brown design
"""

import streamlit as st
import time
import json
import os
from datetime import datetime
from src.agent import run_agent_query
from src.tools.guardrails import validate_query, apply_guardrails

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="FinAgent",
    page_icon="F",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# History Helpers
# ─────────────────────────────────────────────
HISTORY_FILE = "data/chat_history.json"

def load_all_sessions():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return []
    return []

def save_all_sessions(sessions):
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    with open(HISTORY_FILE, "w") as f:
        json.dump(sessions, f, indent=2)

def save_current_session():
    if not st.session_state.messages:
        return
    sessions = load_all_sessions()
    title = "New Chat"
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            title = msg["content"][:50] + ("..." if len(msg["content"]) > 50 else "")
            break
    session = {
        "id": st.session_state.get("session_id", datetime.now().isoformat()),
        "title": title,
        "date": datetime.now().strftime("%b %d, %Y %I:%M %p"),
        "messages": st.session_state.messages,
    }
    updated = False
    for i, s in enumerate(sessions):
        if s["id"] == session["id"]:
            sessions[i] = session
            updated = True
            break
    if not updated:
        sessions.insert(0, session)
    sessions = sessions[:20]
    save_all_sessions(sessions)

# ─────────────────────────────────────────────
# Session State
# ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = datetime.now().isoformat()
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

# ─────────────────────────────────────────────
# CSS — White + Dark Brown, Minimalist
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,300;8..60,400;8..60,500;8..60,600;8..60,700&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

    :root {
        --brown-900: #2c1810;
        --brown-800: #3d231a;
        --brown-700: #4e2e1e;
        --brown-600: #6b3a2a;
        --brown-500: #8b4f3a;
        --brown-400: #a67c6a;
        --brown-300: #c4a695;
        --brown-200: #e0d0c6;
        --brown-100: #f0e8e2;
        --brown-50:  #f8f4f1;
        --white:     #ffffff;
        --text:      #2c1810;
        --text-secondary: #7a6458;
        --text-muted: #a89890;
        --border:    #e8ded6;
    }

    *, .stApp, .stMarkdown, p, span, li, div {
        font-family: 'IBM Plex Sans', sans-serif !important;
    }
    h1, h2, h3, .welcome-title, .sidebar-logo-text {
        font-family: 'Source Serif 4', serif !important;
    }

    .stApp {
        background-color: var(--white);
    }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 1.5rem; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background-color: var(--brown-50);
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem;
    }

    .sidebar-logo {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 0.25rem 0 1.5rem 0;
    }
    .sidebar-logo-mark {
        width: 32px; height: 32px;
        background: var(--brown-900);
        border-radius: 8px;
        display: flex; align-items: center; justify-content: center;
        color: var(--white);
        font-family: 'Source Serif 4', serif !important;
        font-size: 16px; font-weight: 700;
    }
    .sidebar-logo-text {
        font-size: 1.15rem; font-weight: 600; color: var(--brown-900);
        letter-spacing: -0.3px;
    }

    .sidebar-section {
        font-size: 0.65rem; font-weight: 600; text-transform: uppercase;
        letter-spacing: 1.5px; color: var(--text-muted);
        padding: 1.2rem 0 0.4rem 0;
    }

    .filing-item {
        display: flex; align-items: center; gap: 8px;
        padding: 0.45rem 0;
        color: var(--text-secondary); font-size: 0.84rem;
    }
    .filing-dot {
        width: 6px; height: 6px;
        background: var(--brown-400);
        border-radius: 50%;
        flex-shrink: 0;
    }

    .sidebar-meta {
        color: var(--text-muted); font-size: 0.72rem;
        padding-top: 0.5rem; line-height: 1.6;
    }

    /* ── Welcome ── */
    .welcome-container {
        display: flex; flex-direction: column;
        align-items: center; justify-content: center;
        padding: 5rem 1rem 2rem; text-align: center;
    }
    .welcome-mark {
        width: 56px; height: 56px;
        background: var(--brown-900);
        border-radius: 14px;
        display: flex; align-items: center; justify-content: center;
        color: var(--white);
        font-family: 'Source Serif 4', serif !important;
        font-size: 26px; font-weight: 700;
        margin-bottom: 1.5rem;
    }
    .welcome-title {
        font-size: 1.5rem; font-weight: 600; color: var(--brown-900);
        margin-bottom: 0.4rem; letter-spacing: -0.3px;
    }
    .welcome-subtitle {
        color: var(--text-muted); font-size: 0.9rem;
        margin-bottom: 2.5rem; line-height: 1.6;
    }

    /* ── Suggestion Cards ── */
    .suggestions-row {
        display: flex; gap: 10px; justify-content: center;
        flex-wrap: wrap; max-width: 700px; margin: 0 auto;
    }

    /* Style the suggestion buttons through Streamlit */
    div[data-testid="stHorizontalBlock"] .stButton > button {
        background: var(--white) !important;
        color: var(--text-secondary) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        padding: 0.7rem 1rem !important;
        font-weight: 400 !important;
        font-size: 0.82rem !important;
        text-align: left !important;
        line-height: 1.4 !important;
        min-height: 70px !important;
    }
    div[data-testid="stHorizontalBlock"] .stButton > button:hover {
        border-color: var(--brown-400) !important;
        background: var(--brown-50) !important;
        color: var(--brown-900) !important;
        box-shadow: none !important;
        transform: none !important;
    }

    /* ── Chat ── */
    .chat-container {
        max-width: 720px; margin: 0 auto; padding: 1.5rem 1rem;
    }
    .chat-msg {
        display: flex; gap: 14px; margin: 1.5rem 0;
    }
    .chat-avatar {
        width: 30px; height: 30px; border-radius: 8px;
        display: flex; align-items: center; justify-content: center;
        font-size: 12px; font-weight: 700; flex-shrink: 0; margin-top: 2px;
        font-family: 'Source Serif 4', serif !important;
    }
    .avatar-user {
        background: var(--brown-100);
        color: var(--brown-700);
        border: 1px solid var(--border);
    }
    .avatar-agent {
        background: var(--brown-900);
        color: var(--white);
    }
    .chat-bubble { flex: 1; }
    .chat-sender {
        font-size: 0.7rem; font-weight: 600; text-transform: uppercase;
        letter-spacing: 1px; margin-bottom: 0.3rem;
    }
    .sender-user { color: var(--brown-700); }
    .sender-agent { color: var(--brown-500); }
    .chat-text {
        font-size: 0.88rem; line-height: 1.75; color: var(--text);
    }
    .chat-text-muted {
        color: var(--text-secondary);
    }
    .chat-divider {
        border: none; border-top: 1px solid var(--brown-100);
        margin: 0;
    }

    /* ── Input ── */
    .stTextInput > div > div > input {
        background-color: var(--white) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        color: var(--text) !important;
        padding: 0.75rem 1rem !important;
        font-size: 0.9rem !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: var(--brown-400) !important;
        box-shadow: 0 0 0 2px rgba(139, 79, 58, 0.08) !important;
    }
    .stTextInput > div > div > input::placeholder {
        color: var(--text-muted) !important;
    }

    /* ── Primary Buttons (Send, New Chat) ── */
    .stButton > button {
        background: var(--brown-900) !important;
        color: var(--white) !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.55rem 1.5rem !important;
        font-weight: 500 !important;
        font-size: 0.85rem !important;
        transition: all 0.15s !important;
    }
    .stButton > button:hover {
        background: var(--brown-700) !important;
        box-shadow: none !important;
        transform: none !important;
    }

    /* ── History buttons in sidebar ── */
    section[data-testid="stSidebar"] .stButton > button {
        background: transparent !important;
        color: var(--text-secondary) !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.4rem 0.6rem !important;
        font-size: 0.8rem !important;
        font-weight: 400 !important;
        text-align: left !important;
        justify-content: flex-start !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background: var(--brown-100) !important;
        color: var(--brown-900) !important;
    }
    /* Keep New Chat button styled */
    section[data-testid="stSidebar"] .stButton:first-of-type > button {
        background: var(--brown-900) !important;
        color: var(--white) !important;
        font-weight: 500 !important;
        padding: 0.5rem 1rem !important;
        margin-bottom: 0.5rem;
    }
    section[data-testid="stSidebar"] .stButton:first-of-type > button:hover {
        background: var(--brown-700) !important;
    }

    .disclaimer {
        text-align: center; color: var(--text-muted); font-size: 0.7rem;
        padding: 0.5rem; margin-top: 0.25rem;
    }

    /* Divider */
    hr {
        border-color: var(--brown-100) !important;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div class="sidebar-logo-mark">F</div>
        <div class="sidebar-logo-text">FinAgent</div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("New Chat", use_container_width=True):
        save_current_session()
        st.session_state.messages = []
        st.session_state.session_id = datetime.now().isoformat()
        st.session_state.pending_query = None
        st.rerun()

    st.markdown('<div class="sidebar-section">Filings</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="filing-item"><div class="filing-dot"></div>Apple 10-K  —  FY 2025</div>
    <div class="filing-item"><div class="filing-dot"></div>Tesla 10-K  —  FY 2024</div>
    <div class="filing-item"><div class="filing-dot"></div>Alphabet 10-K  —  FY 2024</div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section">History</div>', unsafe_allow_html=True)
    sessions = load_all_sessions()
    if sessions:
        for session in sessions[:8]:
            if st.button(
                session["title"],
                key=f"hist_{session['id']}",
                use_container_width=True,
            ):
                st.session_state.messages = session["messages"]
                st.session_state.session_id = session["id"]
                st.rerun()
    else:
        st.markdown(
            '<div style="color: #a89890; font-size: 0.8rem; padding: 0.3rem 0;">No conversations yet</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("""
    <div class="sidebar-meta">
        Llama 3.3 70B &middot; ChromaDB &middot; 532 chunks<br>
        LangChain &middot; Sentence Transformers
    </div>
    <div class="disclaimer">For informational purposes only.</div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if not st.session_state.messages and st.session_state.pending_query is None:
    st.markdown("""
    <div class="welcome-container">
        <div class="welcome-mark">F</div>
        <div class="welcome-title">Financial Document Analyst</div>
        <div class="welcome-subtitle">
            Ask questions about SEC filings. Get cited answers instantly.
        </div>
    </div>
    """, unsafe_allow_html=True)

    suggestions = [
        "What was Apple's total revenue in 2025?",
        "Compare Apple and Tesla's net income",
        "What are Apple's biggest risk factors?",
        "How much did Tesla spend on R&D?",
        "What was Alphabet's total revenue?",
        "What products did Apple launch in 2025?",
    ]

    cols = st.columns(3)
    for i, s in enumerate(suggestions):
        with cols[i % 3]:
            if st.button(s, key=f"sug_{i}", use_container_width=True):
                st.session_state.pending_query = s
                st.rerun()

else:
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"""
            <div class="chat-msg">
                <div class="chat-avatar avatar-user">Y</div>
                <div class="chat-bubble">
                    <div class="chat-sender sender-user">You</div>
                    <div class="chat-text">{msg["content"]}</div>
                </div>
            </div>
            <hr class="chat-divider">
            """, unsafe_allow_html=True)
        else:
            content = msg["content"].replace("\n", "<br>")
            st.markdown(f"""
            <div class="chat-msg">
                <div class="chat-avatar avatar-agent">F</div>
                <div class="chat-bubble">
                    <div class="chat-sender sender-agent">FinAgent</div>
                    <div class="chat-text">{content}</div>
                </div>
            </div>
            <hr class="chat-divider">
            """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Input
# ─────────────────────────────────────────────
st.markdown("---")
col1, col2 = st.columns([6, 1])
with col1:
    query = st.text_input(
        "Message",
        placeholder="Ask about any SEC filing...",
        label_visibility="collapsed",
    )
with col2:
    send_clicked = st.button("Send", use_container_width=True)

st.markdown('<div class="disclaimer">Responses may contain errors. Verify important financial data independently.</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Process
# ─────────────────────────────────────────────
active_query = None

if st.session_state.pending_query:
    active_query = st.session_state.pending_query
    st.session_state.pending_query = None
elif send_clicked and query:
    active_query = query
elif send_clicked and not query:
    st.warning("Please enter a question.")

if active_query:
    valid, err = validate_query(active_query)
    if not valid:
        st.error(err)
    else:
        st.session_state.messages.append({"role": "user", "content": active_query})

        with st.spinner("Searching documents..."):
            start_time = time.time()
            safe_query = apply_guardrails(active_query)
            answer = run_agent_query(safe_query)
            elapsed = time.time() - start_time

        answer_with_meta = f"{answer}\n\n{elapsed:.1f}s"
        st.session_state.messages.append({"role": "agent", "content": answer_with_meta})
        save_current_session()
        st.rerun()