import os
import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import google.generativeai as genai

# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Configure Gemini
genai.configure(api_key=GEMINI_API_KEY)

# ---- Streamlit UI ----
st.set_page_config(page_title="PDF Chat with Gemini")
st.title("📄 PDF Chat App (Gemini Only)")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
user_question = st.text_input("Ask a question about the PDF:")

# ---- Helper Functions ----
def pdf_to_text(pdf_file):
    """Extract text from PDF"""
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def split_text(text, chunk_size=1000, overlap=100):
    """Split text into chunks for Gemini"""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks = splitter.split_text(text)
    return chunks

def ask_gemini(prompt):
    """Query Gemini 2.5 Flash"""
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content([prompt])
    return response.text

# ---- Main Logic ----
if uploaded_file:
    pdf_text = pdf_to_text(uploaded_file)
    chunks = split_text(pdf_text)

    if user_question:
        # For simplicity, pick first chunk that contains the question keywords
        # Otherwise, just send all text (may truncate for large PDFs)
        relevant_text = "\n".join(chunks[:3])  # first 3 chunks
        prompt = f"You are an expert assistant. Based on the following PDF content, answer the question:\n\n{relevant_text}\n\nQuestion: {user_question}"
        answer = ask_gemini(prompt)
        st.subheader("Answer:")
        st.write(answer)
