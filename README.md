# LangGraph Conversational AI Chatbot with MCP & PDF RAG

An intelligent conversational AI chatbot built using **LangGraph, LangChain, and ChatGroq**, featuring persistent conversation memory, external tool integration through the Model Context Protocol (MCP), web search capabilities, and Retrieval-Augmented Generation (RAG) for PDF-based question answering.

The application is designed with a modular architecture that combines conversational AI, external tools, and document retrieval into a single chatbot interface.

## Key Features

- **Conversational AI:** Generate contextual responses using ChatGroq and the `openai/gpt-oss-20b` model.
- **Persistent Conversation Memory:** Maintain independent conversations using LangGraph checkpointing and SQLite.
- **MCP Integration:** Connect external tools through the Model Context Protocol using `langchain-mcp-adapters`.
- **Web Search:** Retrieve external information using Tavily Search.
- **PDF-Based RAG:** Extract, split, embed, and retrieve relevant information from uploaded PDF documents.
- **Vector Search:** Use FAISS for efficient similarity-based document retrieval.
- **Google Gemini Embeddings:** Generate document embeddings using `models/gemini-embedding-001`.
- **Asynchronous Execution:** Use asynchronous LangGraph execution and a dedicated event loop for backend operations.
- **Streamlit Interface:** Interact with the chatbot through a simple conversational interface.
- **Thread Isolation:** Associate conversations and their documents with independent thread IDs.

> **Development status:** The core conversational architecture and tool integrations have been implemented. PDF RAG integration, persistent multi-document management, and reliable asynchronous streaming are currently under development.

## Architecture

The application consists of three primary workflows.

### 1. Conversational Workflow

```text
           User
             |
             v
       Streamlit UI
             |
             v
          LangGraph
             |
             v
          Chat Node
             |
             v
          ChatGroq
             |
             v
          Response
             |
             v
       SQLite Checkpointer
```

### 2. Tool Integration Workflow

The chatbot uses tool calling to interact with external services.

```text
             User Query
                 |
                 v
              LangGraph
                 |
                 v
          ChatGroq + Tools
                 |
          +------+------+
          |             |
          v             v
      Tavily Search   Time MCP
          |             |
          +------+------+
                 |
                 v
              ToolNode
                 |
                 v
              Chat Node
                 |
                 v
              Response
```

The tool execution workflow uses LangGraph's `ToolNode` and conditional routing to execute tools requested by the language model.

### 3. PDF RAG Workflow

```text
          PDF Upload
               |
               v
          PyPDFLoader
               |
               v
       Text Extraction
               |
               v
   Recursive Character Text Splitter
               |
               v
       Gemini Embeddings
               |
               v
          FAISS Index
               |
               v
       Similarity Search
               |
               v
       Relevant Chunks
               |
               v
           ChatGroq
               |
               v
          Final Answer
```

The intended document-management architecture associates uploaded documents with individual conversation threads to maintain document isolation.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| LLM | ChatGroq |
| Model | `openai/gpt-oss-20b` |
| AI Orchestration | LangGraph |
| LLM Framework | LangChain |
| Frontend | Streamlit |
| Conversation Database | SQLite |
| Async Database | aiosqlite |
| Checkpointing | AsyncSqliteSaver |
| Tool Integration | Model Context Protocol (MCP) |
| MCP Adapter | langchain-mcp-adapters |
| Web Search | Tavily |
| PDF Loading | PyPDFLoader |
| Text Splitting | RecursiveCharacterTextSplitter |
| Embeddings | Google Gemini Embeddings |
| Vector Database | FAISS |
| Environment Variables | python-dotenv |

## Project Structure

Proposed project structure:
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root directory.

```env
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Obtain API credentials from:

- Groq: https://console.groq.com/
- Google AI Studio: https://aistudio.google.com/
- Tavily: https://tavily.com/

Never commit your `.env` file or expose API keys in your repository.

### 5. Run the application

```bash
streamlit run frontend.py
```

## PDF RAG Configuration

The initial PDF retrieval pipeline uses the following configuration:

| Parameter | Value |
|---|---|
| Chunk Size | 1000 characters |
| Chunk Overlap | 200 characters |
| Embedding Model | `models/gemini-embedding-001` |
| Vector Store | FAISS |
| Retrieval Strategy | Similarity Search |
| Top-K | 4 |

### Document Processing

1. Upload a PDF through the Streamlit interface.
2. Extract document text using PyPDFLoader.
3. Split the extracted text into smaller chunks.
4. Generate vector embeddings using Google Gemini.
5. Store embeddings in a FAISS vector index.
6. Retrieve relevant chunks based on the user's question.
7. Pass the retrieved context to ChatGroq for answer generation.

### Document Management

The planned document-management system aims to support:

- Multiple PDFs within a single conversation.
- Unique document IDs.
- Document-specific metadata.
- Intentional document replacement.
- Individual document deletion.
- Thread-specific document retrieval.
- Persistent FAISS indexes.
- Source references containing filenames and page numbers.

## Conversation Memory

The chatbot uses LangGraph's `AsyncSqliteSaver` to persist conversation state.

Each conversation is identified by a unique thread ID:

```python
config = {
    "configurable": {
        "thread_id": thread_id
    }
}
```

This allows users to maintain multiple independent conversations and retrieve previous conversation history.

Conversation checkpoints are stored in SQLite, while vector indexes are managed separately.

## MCP Integration

The application uses the Model Context Protocol (MCP) to connect external tools to the chatbot.

Current integration:

- **Time MCP:** Remote MCP server for time-related functionality.
- **Tavily:** Web search integration for retrieving external information.

MCP tools are discovered using `MultiServerMCPClient` and made available to the language model through LangChain tool binding.

This architecture makes it possible to extend the chatbot with additional external tools without redesigning the entire conversation workflow.

## Future Improvements

- [ ] Complete PDF RAG integration with LangGraph.
- [ ] Support multiple PDFs per conversation.
- [ ] Implement document IDs and version management.
- [ ] Persist FAISS indexes to disk.
- [ ] Add document-specific deletion and replacement.
- [ ] Display source filenames and PDF page references.
- [ ] Improve retrieval accuracy using reranking and similarity thresholds.
- [ ] Implement reliable asynchronous response streaming.
- [ ] Improve MCP tool selection and context efficiency.
- [ ] Add PDF upload progress indicators.
- [ ] Implement automated tests for thread and document isolation.
- [ ] Add better logging and exception handling.

## Learning Outcomes

This project explores practical implementation of:

- Building stateful conversational applications using LangGraph.
- Integrating LLMs with external tools.
- Understanding MCP-based tool communication.
- Implementing persistent conversation memory.
- Building PDF-based RAG pipelines.
- Working with embeddings and vector databases.
- Managing asynchronous execution in Python.
- Designing modular AI application architectures.

## License

This project is intended for educational and portfolio purposes. Add a suitable open-source license before permitting reuse or distribution.

## Author

**Anuj Negi**

B.Tech – Mathematics and Computing

Interested in Generative AI, Machine Learning, Agentic AI, and production-oriented AI applications.
