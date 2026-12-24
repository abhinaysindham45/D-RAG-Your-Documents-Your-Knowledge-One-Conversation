# D-RAG – Your Documents. Your Knowledge. One Conversation.

D-RAG is a document-based Retrieval-Augmented Generation (RAG) application that lets users interact with their documents and web content through natural language.

Instead of manually searching through lengthy documents, users can upload files or provide website URLs, generate AI-powered summaries, and ask questions about the processed content.

## Screenshots

<!-- Add your actual screenshots to assets/images/ -->

### Main Application
![D-RAG Main Application](assets/images/drag-home.png)

### AI-Generated Summary
![D-RAG Summary](assets/images/drag-summary.png)

### Interactive Chatbot
![D-RAG Chatbot](assets/images/drag-chatbot.png)

## Features

- **Document Processing:** Upload PDF documents for text extraction and processing.
- **Website Content Extraction:** Provide website URLs to extract and process web content.
- **AI-Powered Summarization:** Generate summaries of processed content using Google's Gemini API.
- **Conversational Q&A:** Ask questions about uploaded documents and processed website content.
- **Semantic Search:** Retrieve relevant information using vector embeddings and similarity search.
- **Context-Aware Responses:** Generate answers based on retrieved document content.
- **Out-of-Topic Detection:** Identify questions that are unrelated to the processed content.
- **Multiple Document Support:** Process multiple documents together and ask questions across their combined content.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Streamlit | Web application interface |
| LangChain concepts / RAG pipeline | Document retrieval workflow |
| Google Gemini API | Summarization and answer generation |
| Sentence Transformers | Text embedding generation |
| Qdrant | Vector database and similarity search |
| PyMuPDF | PDF text extraction |
| BeautifulSoup | Website content extraction |

## How It Works

D-RAG follows a Retrieval-Augmented Generation workflow.

1. **Input:** Upload PDF documents or provide website URLs.
2. **Extraction:** Extract text from the supplied content.
3. **Chunking:** Split extracted text into smaller chunks for efficient retrieval.
4. **Embedding:** Convert text chunks into numerical vector representations using Sentence Transformers.
5. **Storage:** Store embeddings and their associated text in Qdrant.
6. **Retrieval:** When a user asks a question, search Qdrant for the most relevant chunks.
7. **Generation:** Pass the retrieved context to Gemini to generate a relevant answer.
8. **Response:** Display the answer through the chatbot, using the processed content as its knowledge source.

## Architecture

```text
        PDF Documents / Website URLs
                    |
                    v
             Text Extraction
                    |
                    v
                Chunking
                    |
                    v
           Sentence Transformers
              (Embeddings)
                    |
                    v
             Qdrant Vector DB
                    |
                    |
             User Question
                   |
                   v
             Query Embedding
                   |
                   v
             Similarity Search
                   |
                   v
             Relevant Text Chunks
                   |
                   v
              Google Gemini API
                   |
                   v
             Contextual AI Answer
                   |
                   v
                Streamlit UI
```

## Project Structure

```text
D-RAG/
│
├── app.py                 # Main Streamlit application
├── chat_bot.py            # Floating chatbot interface
├── design.py              # UI design of the application
├── ingestion.py           # File and URL validations and truns to clean text
├── rag_engine.py          # Embedding, Vector Storage, Retrieval and Gemini API call
├── safety_guardrails.py   # Protects the whole pipeline
├── requirements.txt       # Python dependencies
├── .env                   # API keys (not committed)
├── .gitignore
│
├── assets/
│   └── images/            # Application screenshots
│
└── qdrant_data/           # Local vector database (not committed)
```

## Getting Started

### Prerequisites

- Python 3.13 (or another supported Python version)
- Git
- Google Gemini API key

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/D-RAG.git
cd D-RAG
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Replace the placeholder with your own API key.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Environment & Storage

- Gemini API is used for AI-generated summaries and answers.
- Sentence Transformers generates embeddings locally.
- Qdrant stores vectors locally using persistent storage.
- API keys and local database files should not be committed to GitHub.

## Future Improvements

- Support for additional document formats.
- YouTube video content ingestion.
- Improved retrieval using reranking.
- Conversation memory across chat sessions.
- Document-level source citations.
- Cloud-based vector database deployment.
- Enhanced user interface and document management.

## Author

**Abhinay Sindham**

- GitHub: [@abhinaysindham45](https://github.com/abhinaysindham45)
- LinkedIn: [Abhinay Sindham](https://www.linkedin.com/)

---

*D-RAG – Your Documents. Your Knowledge. One Conversation.*
