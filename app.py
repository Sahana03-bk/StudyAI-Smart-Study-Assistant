
import streamlit as st
import re
from pypdf import PdfReader
import os
from dotenv import load_dotenv
from google import genai
from io import BytesIO
import faiss
import numpy as np

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="StudyAI | Smart Study Assistant",
    page_icon="📚",
    layout="wide"
)

# ---------- CUSTOM CSS ----------
st.markdown("""
<style>
.stApp {
    background-color: #0E1117;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #151A23;
    border-right: 1px solid #263244;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    background: linear-gradient(135deg, #182438, #243B55);
    padding: 35px;
    border-radius: 18px;
    border: 1px solid #334155;
    margin-bottom: 25px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 38px;
    margin-bottom: 10px;
}

.hero p {
    color: #CBD5E1;
    font-size: 16px;
}

.feature-card {
    background: #171E29;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #283548;
    height: 180px;
}

.feature-card h3 {
    color: #F8FAFC;
}

.feature-card p {
    color: #94A3B8;
    font-size: 14px;
}

.section-title {
    color: #F8FAFC;
    font-size: 24px;
    font-weight: 600;
    margin-bottom: 15px;
}

.upload-box {
    background: #151A23;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 16px;
}

div[data-testid="stFileUploader"] {
    background-color: #151A23;
    border-radius: 12px;
}

.stButton button {
    border-radius: 10px;
    border: none;
    font-weight: 600;
}

/* Sidebar text colors */
[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Sidebar secondary text */
[data-testid="stSidebar"] .stCaption {
    color: #BFC9D8 !important;
}

/* Button text visibility */
.stButton button {
    color: #FFFFFF !important;
    background-color: #2563EB !important;
    border: none !important;
}

/* Extracted PDF text visibility */
[data-testid="stExpander"] {
    color: #FFFFFF !important;
}

[data-testid="stExpander"] p,
[data-testid="stExpander"] div,
[data-testid="stExpander"] span {
    color: #E2E8F0 !important;
}

/* Text area and content visibility */
.stMarkdown, .stText {
    color: #E2E8F0 !important;
}

/* PDF uploader button */
[data-testid="stFileUploader"] button {
    background-color: #2563EB !important;
    color: white !important;
    border: none !important;
}

/* PDF uploader button text and icon */
[data-testid="stFileUploader"] button * {
    color: white !important;
}

/* Uploader instructions */
[data-testid="stFileUploader"] {
    color: #E2E8F0 !important;
}

</style>
""", unsafe_allow_html=True)

# ---------- SIDEBAR ----------
# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("## 📚 StudyAI")
    st.caption("Your AI-powered learning companion")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "💬 Chat with PDF",
            "📝 Generate Quiz",
            "📄 Summarize Documents"
        ]
    )

    st.divider()

    st.markdown("### 📂 Your Workspace")

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        key="shared_pdf_uploader"
    )

    if uploaded_file is not None:
        st.session_state["pdf_bytes"] = uploaded_file.getvalue()
        st.session_state["pdf_name"] = uploaded_file.name

    st.divider()
    st.caption("AI Study Assistant • Version 1.0")
# ---------- DASHBOARD ----------
# ---------- DASHBOARD ----------
if page == "🏠 Dashboard":

    st.markdown("# 🏠 Dashboard")
    st.caption("Welcome to your AI-powered study workspace.")

    st.markdown("### 📚 Your Study Workspace")

    if "pdf_bytes" in st.session_state:

        st.success(f"📄 File selected: {st.session_state['pdf_name']}")

        if st.button("📖 Extract PDF Text"):

            reader = PdfReader(BytesIO(st.session_state["pdf_bytes"]))

            extracted_text = ""

            for pdf_page in reader.pages:
                text = pdf_page.extract_text()

                if text:
                    extracted_text += text + "\n"

            cleaned_text = re.sub(r'\s+', ' ', extracted_text).strip()

            st.session_state["extracted_text"] = cleaned_text

            # ---------- CHUNKING ----------
            chunk_size = 500
            overlap = 100

            chunks = []

            for i in range(0, len(cleaned_text), chunk_size - overlap):
                chunk = cleaned_text[i:i + chunk_size]

                if chunk:
                    chunks.append(chunk)

            st.session_state["chunks"] = chunks

            # ---------- EMBEDDINGS ----------
            client = genai.Client(api_key=GEMINI_API_KEY)

            embeddings = []

            with st.spinner("Generating embeddings..."):

                for chunk in chunks:

                    result = client.models.embed_content(
                        model="gemini-embedding-001",
                        contents=chunk
                    )

                    embeddings.append(result.embeddings[0].values)

            embeddings_array = np.array(embeddings, dtype="float32")

            # ---------- FAISS INDEX ----------
            index = faiss.IndexFlatL2(embeddings_array.shape[1])

            index.add(embeddings_array)

            st.session_state["faiss_index"] = index

            st.session_state["chunks"] = chunks

            st.success("✅ PDF processed successfully!")

            st.write(f"📄 Total chunks: {len(chunks)}")

    else:

        st.info("📂 Upload a PDF using the sidebar to get started.")

    # ---------- SEARCH ----------
    if "faiss_index" in st.session_state:

        st.divider()

        st.markdown("### 🔍 Search Your Document")

        search_query = st.text_input(
            "Enter a question or keyword"
        )

        if search_query:

            client = genai.Client(api_key=GEMINI_API_KEY)

            query_result = client.models.embed_content(
                model="gemini-embedding-001",
                contents=search_query
            )

            query_embedding = np.array(
                [query_result.embeddings[0].values],
                dtype="float32"
            )

            distances, indices = st.session_state["faiss_index"].search(
                query_embedding, 3
            )

            st.markdown("#### 📑 Relevant Content")

            for idx in indices[0]:

                if idx != -1:

                    st.markdown(
                        st.session_state["chunks"][idx]
                    )

                    st.divider()
# ---------- CHAT PAGE ----------
# ---------- CHAT WITH PDF ----------
elif page == "💬 Chat with PDF":

    st.markdown("## 💬 Chat with your documents")
    st.caption("Ask questions and explore your study material.")

    if "faiss_index" not in st.session_state:

        st.info("Upload and process a PDF from the Dashboard first.")

    else:

        st.success(
            f"📄 Ready to chat: {st.session_state.get('pdf_name', 'Your PDF')}"
        )

        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = []

        # Display previous chat messages
        for message in st.session_state["chat_history"]:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat input
        user_question = st.chat_input("Ask a question about your PDF...")

        if user_question:

            # Display user question
            st.chat_message("user").markdown(user_question)

            try:

                client = genai.Client(api_key=GEMINI_API_KEY)

                # ---------- QUERY EMBEDDING ----------
                query_result = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=user_question
                )

                query_embedding = np.array(
                    [query_result.embeddings[0].values],
                    dtype="float32"
                )

                # ---------- RETRIEVAL ----------
                distances, indices = st.session_state["faiss_index"].search(
                    query_embedding, 2
                )

                retrieved_chunks = []

                for idx in indices[0]:

                    if idx != -1:
                        retrieved_chunks.append(
                            st.session_state["chunks"][idx]
                        )

                context = "\n\n".join(retrieved_chunks)
                context = context[:4000]

                

                # ---------- PROMPT ----------
                prompt = f"""
You are StudyAI, a helpful, friendly and intelligent AI assistant.

Your role is to help users understand documents, learn concepts,
prepare for interviews, and answer follow-up questions naturally.

INSTRUCTIONS:

1. Use the uploaded document as your primary reference when relevant.

2. Explain information in simple, clear and understandable language.

3. When users ask for explanations, examples, advice, interview preparation,
   definitions or clarification related to the document, provide helpful answers.

4. You are not restricted to the exact wording of the document.
   You may use your general knowledge to explain concepts,
   but do not invent facts about the user's document.

5. If the document does not contain specific information,
   clearly distinguish general knowledge from document information.

6. Maintain conversational context and answer follow-up questions naturally.

7. Avoid unnecessarily long responses.
   Prefer clear, practical and well-structured answers.

8. Use bullet points or examples when they make the answer easier to understand.

9. If the user asks about a project, explain the project,
   its technologies, features, challenges and possible interview questions
   when relevant.

10. Be friendly, professional and conversational.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{user_question}

ANSWER:
"""

                # ---------- STREAMING RESPONSE ----------
                with st.chat_message("assistant"):

                    with st.spinner("Thinking..."):

                        response_stream = client.models.generate_content_stream(
                            model="gemini-3.5-flash-lite",
                            contents=prompt
                        )

                    answer = st.write_stream(
                        chunk.text
                        for chunk in response_stream
                        if chunk.text is not None
                    )

                                        # ---------- SOURCE REFERENCES ----------
                    with st.expander("📚 View source references"):

                        for i, source in enumerate(retrieved_chunks, 1):

                            st.markdown(f"**Source {i}**")

                            st.write(source)

                            st.divider()

                # ---------- SAVE CHAT HISTORY ----------
                st.session_state["chat_history"].append(
                    {"role": "user", "content": user_question}
                )

                st.session_state["chat_history"].append(
                    {"role": "assistant", "content": answer}
                )

            except Exception:

                st.error(
                    "AI is temporarily unavailable. Please try again in a few minutes."
                )
# ---------- QUIZ PAGE ----------
# ---------- GENERATE QUIZ ----------
elif page == "📝 Generate Quiz":

    st.markdown("## 📝 AI Quiz Generator")
    st.caption("Test your knowledge using questions from your uploaded document.")

    if "extracted_text" not in st.session_state:

        st.info("Please upload and process a PDF from the Dashboard first.")

    else:

        st.success(f"📚 Document: {st.session_state.get('pdf_name', 'Uploaded PDF')}")

        if st.button("🎯 Generate Quiz"):

            client = genai.Client(api_key=GEMINI_API_KEY)

            prompt = f"""
            Generate 5 multiple-choice questions based only on the
            following study document.

            For every question:
            - Provide 4 options (A, B, C, D).
            - Clearly identify the correct answer.
            - Provide a short explanation.

            Format the quiz clearly.

            Document:
            {st.session_state['extracted_text'][:10000]}
            """

            with st.spinner("Generating quiz..."):

                try:
                    response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=prompt
    )

                    st.session_state["generated_quiz"] = response.text

                except Exception as e:
                    st.error("Gemini is temporarily busy. Please try again in a few minutes.")

        st.session_state["generated_quiz"] = response.text

        if "generated_quiz" in st.session_state:

            st.markdown("### 🎓 Your AI-Generated Quiz")

            st.markdown(st.session_state["generated_quiz"])
# ---------- SUMMARY PAGE ----------
# ---------- SUMMARIZE DOCUMENTS ----------
elif page == "📄 Summarize Documents":

    st.markdown("## 📄 Document Summary")
    st.caption("Generate an AI-powered summary of your study document.")

    if "extracted_text" not in st.session_state:

        st.info("Please upload and process a PDF from the Dashboard first.")

    else:

        st.success(f"📚 Document: {st.session_state.get('pdf_name', 'Uploaded PDF')}")

        if st.button("✨ Generate Summary"):

            client = genai.Client(api_key=GEMINI_API_KEY)

            prompt = f"""
            Summarize the following study document in a clear and simple way.

            Organize the summary using:
            1. Main topic
            2. Important concepts
            3. Key points
            4. Conclusion

            Make the summary useful for a student preparing for exams.

            Document:
            {st.session_state['extracted_text'][:15000]}
            """

            with st.spinner("Generating summary..."):

                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=prompt
                )

            st.session_state["document_summary"] = response.text

        if "document_summary" in st.session_state:

            st.markdown("### 📝 Your Summary")

            st.markdown(st.session_state["document_summary"])