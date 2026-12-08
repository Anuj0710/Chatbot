from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph import add_messages
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv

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

#Workflow
checkpointer = MemorySaver()
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)

