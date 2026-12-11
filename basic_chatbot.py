from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Optional
from langchain_core.messages import BaseMessage, HumanMessage, trim_messages, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import add_messages
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool, BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv

from rag import _get_retriever
from langchain_core.runnables import RunnableConfig

import sqlite3
import aiosqlite
import asyncio
import threading
import shutil
import queue

load_dotenv()

# async loop foor backend tasks
_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()

def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)

def run_async(coro):
    return _submit_async(coro).result()

def submit_async_task(coro):
    # Schedule a coroutine on the backend event loop
    return _submit_async(coro)

def stream_async(async_iterator):
    events = queue.Queue()

    async def pump():
        try:
            async for item in async_iterator:
                events.put(("item", item))
        finally:
            events.put(("done", None))

    future = submit_async_task(pump())
    while True:
        event, item = events.get()
        if event == "done":
            future.result()
            return
        yield item

#Model initialization
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7,
)


#--------Tools--------

@tool
def rag_tool(query: str, thread_id: Optional[str] = None) -> dict:
    """
    Retrieve relevant information from the uploaded PDF for this chat thread.
    Always include the thread_id when calling this tool.
    """
    retriever = _get_retriever(thread_id)
    if retriever is None:
        return {
            "error": "No document indexed for this chat. Upload a PDF first.",
            "query": query,
        }

    result = retriever.invoke(query)
    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    return {
        "query": query,
        "context": context,
        "metadata": metadata,
        "source_file": _THREAD_METADATA.get(str(thread_id), {}).get("filename"),
    }


client = MultiServerMCPClient({
    "time":{
        "transport":"http",
        "url": "https://utcnow.io/mcp"
    }
})

def load_mcp_tools()-> list[BaseTool]:
    try:
        return run_async(client.get_tools())
    except Exception:
        return []

mcp_tools = load_mcp_tools()

search_tool = TavilySearch(
    include_answer=True
)

tools = [search_tool, *mcp_tools, rag_tool]
llm_with_tools = llm.bind_tools(tools) if tools else llm

#Initalizing the State
class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]

    pdf_context : str
    pdf_context_query: str

#--- Nodes
async def chat_node(state: ChatState, config:RunnableConfig):

    messages = state['messages']

    #get current thread id
    thread_id = config['configurable'].get('thread_id')

    #current user question
    user_messages = [
        msg for msg in messages
        if isinstance(msg, HumanMessage)
    ]

    query = user_messages[-1].content if user_messages else ""

    # Only retrieve when the question changes
    pdf_context = state.get("pdf_context", "")
    previous_query = state.get("pdf_context_query", "")

    if query and query != previous_query:

        retriever = _get_retriever(thread_id)

        if retriever:

            # Retrieve relevant PDF chunks
            retrieved_docs = await retriever.ainvoke(query)

            pdf_context = "\n\n".join(
                doc.page_content
                for doc in retrieved_docs
            )

        else:
            pdf_context = ""

    # Add PDF context without permanently adding it
    # to the conversation messages
    messages_for_llm = list(messages)

    if pdf_context:

        context_message = SystemMessage(
            content=f"""
            You are answering a question using an uploaded PDF.

            Use the following retrieved context when relevant.

            If the answer is not present in the context,
            clearly say that the PDF does not provide
            sufficient information.

            Retrieved PDF Context:

            {pdf_context}
            """
        )

        messages_for_llm.insert(0, context_message)
    
    response = await llm_with_tools.ainvoke(messages_for_llm)
    return {
        "messages": [response],
        "pdf_context": pdf_context,
        "pdf_context_query": query
    }

tool_node = ToolNode(tools)

#-------- Checkpointer----------

#Connecting To Database
async def _init_checkpointer():
    conn = await aiosqlite.connect(database='chatbot.db')
    return AsyncSqliteSaver(conn)

checkpointer = run_async(_init_checkpointer())

#--------- Graph---------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")

if tool_node:
    graph.add_node("tools",tool_node)
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools","chat_node")
else:
    graph.add_edge("chat_node",END)

chatbot = graph.compile(checkpointer=checkpointer)

async def _retrieve_all_threads():

    threads = {}

    async for checkpoint in checkpointer.alist(None):

        thread_id = checkpoint.config['configurable']['thread_id']
        timestamp = checkpoint.checkpoint['ts']

        if thread_id not in threads or timestamp > threads[thread_id]:
            threads[thread_id] = timestamp

    return sorted(
        threads,
        key=threads.get,
        reverse=True
    )

def retrieve_all_threads():
    return run_async(_retrieve_all_threads())


async def _delete_all_threads():

    thread_ids = set()

    async for checkpoint in checkpointer.alist(None):
        thread_id = checkpoint.config['configurable']['thread_id']
        thread_ids.add(thread_id)

    for thread_id in thread_ids:
        await checkpointer.adelete_thread(thread_id)

    print("All conversations deleted successfully!")


def delete_all_threads():
    run_async(_delete_all_threads())