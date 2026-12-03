# StudyAI – Smart AI Study Assistant

An AI-powered study assistant built with Python and Streamlit that helps users understand PDF documents, ask questions, generate summaries, and create quizzes using Generative AI and Retrieval-Augmented Generation (RAG).

## Features

- **Chat with PDF:** Ask questions and get answers based on uploaded documents.
- **RAG-Based Search:** Retrieve relevant document chunks using embeddings and FAISS vector search.
- **AI Summarization:** Generate concise summaries of uploaded documents.
- **Smart Quiz Generation:** Create quizzes from document content.
- **Conversational Chat:** Maintain recent conversation context for follow-up questions.
- **Streaming Responses:** Display AI responses progressively.
- **Source References:** Show relevant document sources used for answering.

## Technologies Used

- Python
- Streamlit
- Google Gemini API
- Retrieval-Augmented Generation (RAG)
- FAISS
- NumPy
- PyPDF
- Embeddings and Vector Search

## How It Works

1. Upload a PDF document.
2. Extract and clean text from the PDF.
3. Split the text into smaller overlapping chunks.
4. Generate embeddings for the chunks.
5. Store and search embeddings using FAISS.
6. Retrieve relevant chunks based on the user's question.
7. Generate context-aware responses using Google Gemini.

## Installation

Clone the repository:

```bash
git clone https://github.com/Sahana03-bk/StudyAI-Smart-Study-Assistant.git
cd StudyAI-Smart-Study-Assistant
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## API Configuration

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

Replace `your_api_key_here` with your Google Gemini API key.

**Never upload your actual API key to GitHub.**

## Run the Application

```bash
streamlit run app.py
```

## Project Purpose

StudyAI demonstrates practical implementation of Generative AI, LLM integration, document processing, vector search, and RAG-based question answering in an interactive study assistant.

## Author

Sahana B K

GitHub: [Sahana03-bk](https://github.com/Sahana03-bk)
