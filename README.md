# AI Knowledge Assistant

An AI-powered document intelligence application that enables users to upload, organize, and query their documents using natural language.

Built using a hybrid Retrieval-Augmented Generation (RAG) architecture, the application combines dense semantic retrieval and BM25 keyword retrieval. Weighted Reciprocal Rank Fusion (RRF) merges the results, and a Cross-Encoder reranker improves retrieval relevance before the LLM generates context-grounded answers.

The system supports multi-user authentication, document management, conversation history, context-aware follow-up questions, and retrieval and answer-quality evaluation.

Built with **FastAPI, Streamlit, LangChain, ChromaDB, and Ollama/Groq**.

## Live Demo

Try the deployed application:

**[Launch AI Knowledge Assistant](https://knarasimha-ai-knowledge-assistant.streamlit.app/)**

The frontend is hosted on Streamlit Community Cloud.
The FastAPI backend is currently hosted locally and exposed
through a Cloudflare Quick Tunnel. The backend computer and
tunnel must remain active for the application to function.

## Application Screenshots

### Dashboard

![Dashboard](screenshots/dashboard.png)

### Document Management

![Document Management](screenshots/document-management.png)

### AI Question Answering

![RAG Answer](screenshots/rag-answer.png)

### Document Sharing

![Document Sharing](screenshots/document-sharing.png)

## Key Features

### AI-powered document question answering

- Ask questions about uploaded documents.
- Supports PDF, DOCX, and TXT files.
- Hybrid retrieval using dense and BM25 search.
- Weighted Reciprocal Rank Fusion (RRF).
- Cross-Encoder reranking.
- Streaming and standard question-answering endpoints.
- Context-grounded answers with fallback responses when information is unavailable.
- Follow-up question understanding and conversation context.
- Automatic Ollama fallback when Groq encounters rate limits.

### User authentication and security

- User registration and login.
- JWT-based authentication.
- Password hashing using Argon2.
- User-specific document access and isolation.

### Document management

- Upload and manage documents.
- Document metadata, categories, and tags.
- Search, filtering, and sorting.
- Document preview and download.
- Bulk document operations.
- Document reprocessing.
- ZIP download.
- Document collections.
- Document sharing with view/download permissions.
- Document version management and restoration.
- Document activity tracking.

### Chat management

- Create and manage chat sessions.
- Conversation history.
- Conversation summaries.
- Context-aware follow-up questions.

### Evaluation and performance

- Retrieval evaluation.
- Answer-quality evaluation.
- Precision@K, Recall@K, Hit Rate@K, and MRR.
- Answer relevance, faithfulness, and correctness evaluation.
- Retrieval and pipeline performance benchmarking.
- JSON and CSV evaluation reports.

## Technology Stack

| Component                 | Technology                           |
| ------------------------- | ------------------------------------ |
| Backend                   | FastAPI                              |
| Frontend                  | Streamlit                            |
| Programming language      | Python                               |
| LLM orchestration         | LangChain                            |
| Vector database           | ChromaDB                             |
| Embeddings                | HuggingFace Sentence Transformers    |
| Embedding model           | all-MiniLM-L6-v2                     |
| Dense retrieval           | ChromaDB                             |
| Keyword retrieval         | BM25                                 |
| Hybrid ranking            | Weighted Reciprocal Rank Fusion      |
| Reranking                 | Sentence Transformers Cross-Encoder  |
| Reranker model            | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM providers             | Ollama and Groq                      |
| Authentication            | JWT                                  |
| Password hashing          | Argon2                               |
| Database                  | SQLite                               |
| Document processing       | PyPDF, docx2txt                      |
| Environment configuration | python-dotenv                        |
| Automated testing         | pytest                               |

## System Architecture

```text
                    USER
                      |
                      v
              Streamlit Frontend
                      |
                      v
                FastAPI Backend
                      |
              Authentication Layer
                      |
          +-----------+-----------+
          |                       |
          v                       v
   DOCUMENT INGESTION       QUESTION ANSWERING
          |                       |
     Upload Document         Ask a Question
          |                       |
          v                       v
   Document Processing      Query Rewriting
          |                       |
          v                       v
    Text Extraction         Hybrid Retrieval
          |                  /          \
          v                 v            v
     Text Chunking      Dense Search   BM25 Search
   (1000 / 200 overlap)      |            |
          |                  +-----+------+
          v                        |
     Embeddings                    v
          |                 Weighted RRF
          v                        |
       ChromaDB                    v
    knowledge_base          Cross-Encoder
          |                  Reranking
          |                        |
          +------------------------+
                                   |
                                   v
                            Relevant Context
                                   |
                                   v
                               Primary LLM
                                   |
                                  Groq
                                   |
                            Rate Limit Error?
                                   |
                                   v
                             Ollama Fallback
                                   |
                                   v
                            Generated Answer
                                   |
                                   v
                             Streamlit UI
```

## Project Structure

```text

AI_Knowledge_Assistant/
|
|-- backend/
| |-- api/
| | |-- routes.py
| |
| |-- auth/
| | |-- authentication.py
| |
| |-- document_management/
| | |-- activity_log.py
| | |-- collections.py
| | |-- document_registry.py
| |
| |-- embeddings/
| | |-- embedding_model.py
| |
| |-- evaluation/
| | |-- answer_evaluation_dataset.py
| | |-- answer_evaluation_runner.py
| | |-- answer_evaluator.py
| | |-- evaluation_dataset.py
| | |-- evaluation_runner.py
| | |-- performance_benchmark.py
| | |-- rag_evaluator.py
| |
| |-- loaders/
| | |-- pdf_loader.py
| | |-- docx_loader.py
| | |-- txt_loader.py
| |
| |-- processing/
| | |-- chunking.py
| |
| |-- rag/
| | |-- chain.py
| | |-- prompt.py
| |
| |-- reranking/
| | |-- reranker.py
| |
| |-- retrieval/
| | |-- dense_search.py
| | |-- bm25_search.py
| | |-- hybrid_search.py
| |
| |-- services/
| | |-- chat_history.py
| | |-- llm_service.py
| |
| |-- vectorstore/
| | |-- chroma_db.py
| |
| |-- main.py
|
|-- frontend/
| |-- app.py
|
|-- tests/
| |-- test_bm25_search.py
| |-- test_dense_search.py
| |-- test_embedding_model.py
| |-- test_hybrid_search.py
| |-- test_rag_chain.py
| |-- test_reranker.py
|
|-- requirements.txt
|-- .env
|-- README.md
```

Runtime directories and local databases are created or populated as the application runs.

## Installation and Setup

**Prerequisites:**

- Python 3.12 or a compatible Python 3 version.
- Git (for cloning the repository).
- Ollama installed locally if using Ollama or automatic fallback.
- A Groq API key if using Groq.

### 1. Clone or download the project

Open a terminal in the project directory:

```powershell
cd AI_Knowledge_Assistant
```

### 2. Create a virtual environment

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create your local environment file by copying the example:

```powershell
Copy-Item .env.example .env
```

Open `.env` and configure the following variables:

| Variable                      | Description                                      |
| ----------------------------- | ------------------------------------------------ |
| `LLM_PROVIDER`                | LLM provider: `groq` or `ollama`                 |
| `GROQ_API_KEY`                | Your Groq API key                                |
| `GROQ_MODEL`                  | Groq model name                                  |
| `OLLAMA_MODEL`                | Local Ollama model used as fallback              |
| `JWT_SECRET_KEY`              | Secret key used for JWT authentication           |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | JWT token expiration time in minutes             |
| `DATA_DIR`                    | Directory for SQLite databases and JSON metadata |
| `DOCUMENTS_DIR`               | Directory for uploaded documents                 |
| `CHROMA_DB_DIR`               | Directory for the ChromaDB vector database       |

Leave the storage directory variables empty to use the default local directories:

- `DATA_DIR`: Project root directory.
- `DOCUMENTS_DIR`: `documents/`
- `CHROMA_DB_DIR`: `chroma_db/`

For deployment, configure these variables to point to persistent storage directories.
Generate a secure JWT secret using:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Copy the generated value into `JWT_SECRET_KEY`.

**Important:**

- Never commit your actual `.env` file or API keys to GitHub.
- `.env.example` contains placeholders only.
- Ensure the configured LLM provider and its required credentials are available.

### 5. Configure the LLM Provider

The application supports two LLM providers: Groq and Ollama.

**Groq (default configuration)**

The supplied `.env.example` configures Groq as the primary LLM provider.

Add your Groq API key to `.env`:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

**Ollama (local LLM)**

To use Ollama as the primary provider, install Ollama and download the model:

```powershell
ollama pull llama3.2
```

Update `.env`:

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2
```

**Automatic fallback**

When Groq encounters a rate limit during RAG question rewriting or answer generation, the application can switch to Ollama automatically.

For local deployment, ensure Ollama is installed, running, and has the configured model available.

For cloud deployment, Ollama must be hosted separately and accessible to the backend. Installing the `langchain-ollama` package alone does not provide an Ollama server.

The Hugging Face embedding model and Cross-Encoder model are downloaded automatically when first required.

### 6. Start the backend

Start FastAPI:

```powershell
uvicorn backend.main:app --port 8000 --log-level debug
```

Backend URL:

```text
http://127.0.0.1:8000
```

Swagger API documentation:

```text
http://127.0.0.1:8000/docs
```

These URLs are for local development only. They are accessible from the computer running the application. Other users must run their own backend and frontend instances, or use the publicly deployed application when available.

### 7. Start the frontend

Open a second terminal, activate the virtual environment, and run:

```powershell
streamlit run frontend/app.py --server.port 8505
```

Frontend URL:

```text
http://localhost:8505
```

Register an account or log in to start using the application.

## RAG Implementation Details

### Document chunking

Documents are split using LangChain's `RecursiveCharacterTextSplitter`.

| Setting       | Value |
| ------------- | ----: |
| Chunk size    |  1000 |
| Chunk overlap |   200 |

### Embeddings

The application uses:

```text
sentence-transformers/all-MiniLM-L6-v2
```

The embedding model is cached using `lru_cache` to avoid repeatedly loading the model.

### Hybrid retrieval

The retrieval pipeline combines:

1. Dense retrieval using ChromaDB.
2. Keyword retrieval using BM25.
3. Weighted Reciprocal Rank Fusion.

Default configuration:

| Parameter               | Value |
| ----------------------- | ----: |
| Dense weight            |   1.0 |
| BM25 weight             |   1.0 |
| RRF constant            |    60 |
| Initial retrieval count |    10 |
| Final hybrid results    |     5 |

### Cross-Encoder reranking

Retrieved documents are reranked using:

```text
cross-encoder/ms-marco-MiniLM-L-6-v2
```

The reranking stage:

- Calculates relevance scores for question-document pairs.
- Sorts documents by relevance.
- Filters documents below the configured relevance threshold.
- Removes duplicate pages.
- Returns the highest-ranked results.

### LLM generation

The application supports two LLM providers:

- Ollama for locally hosted models.
- Groq for cloud-hosted inference.

The RAG prompt enforces document-grounded answers and avoids adding unsupported information.

## API Overview

The main API routes include:

| Method | Endpoint                                                  | Description               |
| ------ | --------------------------------------------------------- | ------------------------- |
| POST   | `/auth/register`                                          | Register a user           |
| POST   | `/auth/login`                                             | Authenticate a user       |
| GET    | `/auth/me`                                                | Get current user          |
| POST   | `/upload`                                                 | Upload a document         |
| POST   | `/ask`                                                    | Ask a question            |
| POST   | `/ask/stream`                                             | Stream an answer          |
| GET    | `/documents`                                              | List accessible documents |
| GET    | `/documents/shared`                                       | List shared documents     |
| POST   | `/documents/{filename}/share`                             | Share a document          |
| GET    | `/documents/{filename}/preview`                           | Preview a document        |
| GET    | `/documents/{filename}/download`                          | Download a document       |
| POST   | `/documents/{filename}/reprocess`                         | Reprocess a document      |
| GET    | `/documents/{filename}/versions`                          | List document versions    |
| POST   | `/documents/{filename}/versions`                          | Create a version          |
| POST   | `/documents/{filename}/versions/{version_number}/restore` | Restore a version         |
| GET    | `/collections`                                            | List collections          |
| POST   | `/collections`                                            | Create a collection       |
| POST   | `/chats`                                                  | Create a chat session     |
| GET    | `/chats`                                                  | List chat sessions        |

For complete endpoint details and request schemas, visit:

```text
http://127.0.0.1:8000/docs
```

## Running Automated Tests

The project includes automated tests for retrieval, embeddings, reranking, and the RAG chain.

Run the test suite:

```powershell
python -m pytest tests/ -v
```

Run an individual test module:

```powershell
python -m pytest tests/test_hybrid_search.py -v
```

## Running Evaluation

### Retrieval evaluation

```powershell
python -m backend.evaluation.evaluation_runner
```

Evaluates retrieval performance using the project's retrieval evaluation dataset.

### Answer-quality evaluation

```powershell
python -m backend.evaluation.answer_evaluation_runner
```

Evaluates generated answers for:

- Answer relevance.
- Faithfulness to the provided context.
- Answer correctness.

### Performance benchmarking

```powershell
python -m backend.evaluation.performance_benchmark
```

Measures retrieval and pipeline execution performance.

Evaluation reports are exported in JSON and CSV formats under:

```text
evaluation_reports/
```

## Logging

Application logging is configured in `backend/main.py`.

Logs are written to:

```text
logs/app.log
```

The application uses INFO-level logging by default, with more detailed diagnostic logging available when required.

## Security

- JWT-based authentication.
- Argon2 password hashing.
- User-specific document isolation.
- Permission-based document sharing.
- Access validation for document previews and downloads.
- Environment-based storage of secret configuration.

## Future Improvements

Potential extensions include:

- More advanced retrieval strategies.
- Improved evaluation datasets and automated quality comparisons.
- Additional LLM providers.
- Deployment using Docker.
- Production database integration.
- More comprehensive monitoring and observability.

## License

Add an appropriate license before distributing or publishing this project.

## Testing Results

The application includes automated tests covering:

- Dense retrieval
- BM25 keyword retrieval
- Hybrid retrieval
- Embedding model
- Cross-Encoder reranking
- RAG question-answering chain

**Latest test execution:**

```text
72 passed
```
