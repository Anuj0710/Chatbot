import streamlit as st
from basic_chatbot import chatbot, retrieve_all_threads, delete_all_threads, run_async, stream_async
from langchain_core.messages import HumanMessage, AIMessageChunk, SystemMessage
import uuid
from rag import ingest_pdf

# ************************* Page Config & Custom CSS ***************
st.set_page_config(page_title="Chatbot", page_icon="💬", layout="wide")

st.markdown("""
<style>
    /* Main background & typography */
    .stApp {
        background-color: #121215;
        color: #E4E4E7;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #18181C;
        border-right: 1px solid #27272A;
    }

    /* Sidebar gradient title */
    .sidebar-brand {
        font-size: 1.55rem;
        font-weight: 700;
        background: linear-gradient(90deg, #60A5FA, #A78BFA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Primary 'New Chat' button styling */
    div[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #27272F 0%, #1F1F27 100%);
        border: 1px solid #6366F1;
        color: #FFFFFF;
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    div[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
        border-color: #818CF8;
        box-shadow: 0 0 12px rgba(99, 102, 241, 0.35);
    }

    /* Secondary sidebar buttons (Conversations & Delete) */
    div[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background-color: transparent;
        border: 1px solid transparent;
        color: #A1A1AA;
        border-radius: 8px;
        text-align: left;
        justify-content: flex-start;
        padding: 0.45rem 0.75rem;
        transition: all 0.15s ease;
    }
    div[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
        background-color: #27272A;
        color: #F4F4F5;
    }

    /* Active thread highlight pill */
    .active-thread-pill {
        background-color: #27272F;
        border-left: 3px solid #6366F1;
        color: #FFFFFF;
        padding: 0.5rem 0.75rem;
        border-radius: 8px;
        font-size: 0.88rem;
        font-weight: 500;
        margin-bottom: 0.35rem;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Top session header bar */
    .session-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 0.75rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid #27272A;
    }
    .session-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: #F4F4F5;
    }
    .status-badge {
        font-size: 0.8rem;
        color: #34D399;
        background-color: rgba(52, 211, 153, 0.1);
        border: 1px solid rgba(52, 211, 153, 0.25);
        padding: 3px 10px;
        border-radius: 999px;
    }

    /* Chat message cards */
    div[data-testid="stChatMessage"] {
        background-color: #1B1B20;
        border: 1px solid #27272A;
        border-radius: 14px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.85rem;
    }

    /* Quick prompt pills */
    .stMainBlockContainer .stButton > button {
        background-color: #1E1E24;
        border: 1px solid #2E2E38;
        color: #D4D4D8;
        border-radius: 999px;
        font-size: 0.82rem;
        padding: 0.3rem 0.85rem;
        transition: all 0.15s ease;
    }
    .stMainBlockContainer .stButton > button:hover {
        border-color: #6366F1;
        background-color: #252530;
        color: #FFFFFF;
    }
</style>
""", unsafe_allow_html=True)


# ************************* Utility Functions ***************

def generate_thread_id():
    thread_id = uuid.uuid4()
    return str(thread_id)

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].insert(0, thread_id)

def load_conversation(thread_id):
    state = run_async(
        chatbot.aget_state(config={'configurable': {'thread_id': thread_id}})
    )
    if not state.values:
        return []

    return state.values.get('messages', [])


# ************************* Session State Setup ***************

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

add_thread(st.session_state['thread_id'])


# ************************* Sidebar UI ***************

with st.sidebar:
    st.markdown('<div class="sidebar-brand">💬 Chatbot</div>', unsafe_allow_html=True)

    if st.button("＋ New Chat", type="primary", use_container_width=True):
        reset_chat()
        st.rerun()

    if st.button("🗑️ Delete All Chats", type="secondary", use_container_width=True):
        delete_all_threads()
        st.session_state['chat_threads'] = []
        st.session_state['message_history'] = []
        st.session_state['thread_id'] = generate_thread_id()
        st.rerun()

    st.markdown("---")
    st.caption("PDF KNOWLEDGE BASE")

    uploaded_file = st.file_uploader(
        "Upload your pdf",
        type=["pdf"]
    )

    if uploaded_file is not None:
        if st.button("process pdf", use_container_width=True):
            metadata = ingest_pdf(
                file_bytes=uploaded_file.getvalue(),
                thread_id=st.session_state['thread_id'],
                filename=uploaded_file.name
            )
            st.success(
                f"PDF processed! "
                f"{metadata['chunks']} chunks created."
            )

    st.markdown("---")
    st.caption("MY CONVERSATIONS")

    for thread_id in st.session_state['chat_threads']:
        short_label = f"Session {thread_id[:8]}..."
        is_active = (thread_id == st.session_state['thread_id'])

        if is_active:
            st.markdown(
                f'<div class="active-thread-pill">💬 {short_label} (Active)</div>',
                unsafe_allow_html=True
            )
        else:
            if st.button(f"💬 {short_label}", key=f"thread_{thread_id}", use_container_width=True):
                st.session_state['thread_id'] = thread_id
                messages = load_conversation(thread_id)

                temp_messages = []
                for message in messages:
                    if isinstance(message, HumanMessage):
                        role = 'user'
                    else:
                        role = 'assistant'
                    temp_messages.append({'role': role, 'content': message.content})

                st.session_state['message_history'] = temp_messages
                st.rerun()


# ************************* Main Chat Canvas ***************

active_short_id = st.session_state['thread_id'][:8]
st.markdown(f"""
<div class="session-header">
    <div class="session-title">Session {active_short_id}... <span style="color:#71717A; font-weight:400;">(Active)</span></div>
    <div class="status-badge">● Connected</div>
</div>
""", unsafe_allow_html=True)

# Empty state welcome banner when no messages exist yet
if not st.session_state['message_history']:
    st.markdown("""
    <div style="text-align:center; padding: 3rem 1rem 1.5rem 1rem; color:#A1A1AA;">
        <h3 style="color:#F4F4F5; margin-bottom:0.4rem;">How can I help you today?</h3>
        <p style="font-size:0.92rem;">Start typing below, upload a PDF in the sidebar, or pick a quick prompt.</p>
    </div>
    """, unsafe_allow_html=True)

# Render chat history
for message in st.session_state['message_history']:
    avatar = "🧑" if message['role'] == 'user' else "🤖"
    with st.chat_message(message['role'], avatar=avatar):
        st.markdown(message['content'])

# Quick starter prompt pills
quick_prompts = [
    "Summarize my notes",
    "Write a Python script",
    "Generate an image",
    "Explain a concept"
]
cols = st.columns(len(quick_prompts))
selected_pill = None
for idx, prompt_text in enumerate(quick_prompts):
    if cols[idx].button(prompt_text, key=f"pill_{idx}", use_container_width=True):
        selected_pill = prompt_text

user_input = st.chat_input("Type Here")
active_prompt = selected_pill or user_input

CONFIG = {
    'configurable': {'thread_id': st.session_state['thread_id']},
    "metadata": {
        "thread_id": st.session_state["thread_id"]
    },
    "run_name": "chat_turn"
}

if active_prompt:
    st.session_state['message_history'].append({'role': 'user', 'content': active_prompt})
    with st.chat_message('user', avatar="🧑"):
        st.markdown(active_prompt)

    with st.chat_message('assistant', avatar="🤖"):
        def generate_response():
            for message_chunk, metadata in stream_async(
                chatbot.astream(
                    {'messages': [
                        SystemMessage(
                            content=(
                                "You are a helpful assistant. "
                                "When the user requests image generation, "
                                "use the available ComfyUI tools. "
                                "Do not claim an image was generated "
                                "unless the tool succeeds."
                            )
                        ),
                        HumanMessage(content=active_prompt),
                    ]},
                    config=CONFIG,
                    stream_mode="messages",
                )
            ):
                if metadata.get("langgraph_node") != "chat_node":
                    continue

                if isinstance(message_chunk, AIMessageChunk):
                    if isinstance(message_chunk.content, str) and message_chunk.content:
                        yield message_chunk.content

        ai_message = st.write_stream(generate_response())

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})

    ordered_threads = retrieve_all_threads()
    if st.session_state['thread_id'] not in ordered_threads:
        ordered_threads.insert(0, st.session_state['thread_id'])
    st.session_state['chat_threads'] = ordered_threads
    st.rerun()