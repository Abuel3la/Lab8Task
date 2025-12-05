import os
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from huggingface_hub import InferenceClient

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS as LCFAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.llms.base import LLM
from typing import Optional, List, Any
from pydantic import BaseModel, Field

# HF Token
HF_TOKEN = os.environ.get("HF_TOKEN")
if HF_TOKEN is None:
    st.warning("No HuggingFace token found.")
    st.stop()

client = InferenceClient(model="google/gemma-2-2b-it", token=HF_TOKEN)

class GemmaLangChainWrapper(LLM):
    client: Any = Field(...)
    max_tokens: int = 500

    @property
    def _llm_type(self):
        return "gemma_hf_api"

    def _call(self, prompt: str, stop=None):
        response = self.client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=0.2,
        )
        return response.choices[0].message["content"]

gemma_llm = GemmaLangChainWrapper(client=client)

@st.cache_data
def load_pdf_text(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        t = page.extract_text()
        if t:
            text += t + "\n"
    return text

@st.cache_resource
def build_rag_pipeline(pdf_path):
    all_text = load_pdf_text(pdf_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=100)
    documents = splitter.create_documents([all_text])
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vectorstore = LCFAISS.from_documents(documents, embedding_model)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    qa_chain = RetrievalQA.from_chain_type(llm=gemma_llm, retriever=retriever, chain_type="stuff")
    return qa_chain, retriever

st.set_page_config(page_title="RAG Chatbot", layout="centered")
st.title("RAG Chatbot — Document Grounded Q&A")

pdf_path = "/kaggle/input/lab-8-dataset/GUC_573_67_58029_2025-10-17T18_19_57.pdf"

qa_chain, retriever = build_rag_pipeline(pdf_path)

question = st.text_input("Ask a question:")
if st.button("Ask"):
    answer = qa_chain.run(question)
    st.write("### Answer:")
    st.write(answer)
