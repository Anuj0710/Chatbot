import streamlit as st
from basic_chatbot import chatbot, retrieve_all_threads, delete_all_threads, run_async, stream_async
from langchain_core.messages import HumanMessage, AIMessageChunk, SystemMessage
import uuid
from rag import ingest_pdf
#************************* Utility Function ***************

def generate_thread_id():
    thread_id = uuid.uuid4()
    return str(thread_id)

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id']  = thread_id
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

    return state.values.get('messages',[])

# Using session state to store chat history

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

add_thread(st.session_state['thread_id'])


st.sidebar.title("Chatbot")

if st.sidebar.button("New Chat"):
    reset_chat()

if st.sidebar.button("Delete All Chats"):

    delete_all_threads()

    st.session_state['chat_threads'] = []
    st.session_state['message_history'] = []
    st.session_state['thread_id'] = generate_thread_id()

    st.rerun()

st.sidebar.header("My conversations")

for thread_id in st.session_state['chat_threads']:
    if st.sidebar.button(thread_id):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []
        for message in messages:
            if isinstance(message, HumanMessage):
                role = 'user'
            else:
                role = 'assistant'
            temp_messages.append({'role' : role, 'content' : message.content})

        st.session_state['message_history'] = temp_messages

for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.write(message['content'])
# {'role': 'user', 'content' : 'Hi'}
# {'role': 'assistant', 'content' : 'Hello , how are you'}

user_input = st.chat_input("Type Here")

CONFIG = {
    'configurable': {'thread_id': st.session_state['thread_id']},
    "metadata":{
        "thread_id": st.session_state["thread_id"]
    },
    "run_name": "chat_turn"
}

#------ pdf uploader tool ----

uploaded_file = st.file_uploader(
    "Upload your pdf",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("process pdf"):

        metadata= ingest_pdf(
            file_bytes=uploaded_file.getvalue(),
            thread_id=st.session_state['thread_id'],
            filename=uploaded_file.name
        )

        st.success(
            f"PDF processed! "
            f"{metadata['chunks']} chunks created."
        )

if user_input:

    st.session_state['message_history'].append({'role': 'user', 'content' : user_input})
    with st.chat_message('user'):
        st.write(user_input)

    #response = chatbot.invoke({'messages': [HumanMessage(content=user_input)]},config=CONFIG)
    #ai_message = response['messages'][-1].content

    with st.chat_message('assistant'):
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
                        HumanMessage(content=user_input),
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
    st.session_state['message_history'].append({'role': 'assistant', 'content' : ai_message})

    ordered_threads = retrieve_all_threads()
    if st.session_state['thread_id'] not in ordered_threads:
        ordered_threads.insert(0, st.session_state['thread_id'])
    st.session_state['chat_threads'] = ordered_threads