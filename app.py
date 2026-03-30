import streamlit as st
from pdf_utils import extract_text_from_pdf
from rag_utils import (
    chunk_text,
    get_embeddings,
    build_faiss_index,
    retrieve_relevant_chunks,
    answer_question
)

st.title("📄 Chat with PDFs")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    with st.spinner("Processing PDF..."):
        text = extract_text_from_pdf(uploaded_file)
        chunks = chunk_text(text)
        embeddings = get_embeddings(chunks)
        index = build_faiss_index(embeddings)

    st.success("PDF processed!")

    question = st.text_input("Ask a question:")

    if st.button("Ask") and question:
        with st.spinner("Thinking..."):
            relevant_chunks = retrieve_relevant_chunks(
                question, chunks, index
            )
            answer = answer_question(question, relevant_chunks)

        st.subheader("Answer")
        st.write(answer)