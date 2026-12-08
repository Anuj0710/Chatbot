from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from dotenv import load_dotenv
import sqlite3

load_dotenv()

#Initalizing the State
class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]

#Model initialization
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7,
    max_retries=2
)

#Node 
def chat_node(state: ChatState):

    #take user query from state
    messages = state['messages']

    #send to llm 
    response = llm.invoke(messages)

    #response store stat
    return {'messages': [response]}

#Connecting To Database
conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)
#Workflow
checkpointer = SqliteSaver(conn=conn)
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)

def retrieve_all_threads():
    threads = {}
    for checkpoint in checkpointer.list(None):
        thread_id = checkpoint.config['configurable']['thread_id']
        timestamp = checkpoint.checkpoint['ts']

        if thread_id not in threads or timestamp > threads[thread_id]:
            threads[thread_id] = timestamp

    return sorted(
        threads,
        key=threads.get,
        reverse=True
    )

def delete_all_threads():

    conn.execute("DELETE FROM checkpoints")
    conn.execute("DELETE FROM writes")

    conn.commit()

    print("All conversations deleted successfully!")