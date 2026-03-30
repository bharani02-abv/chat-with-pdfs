import numpy as np
import faiss
from openai import OpenAI
from os import getenv
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=getenv("OPENAI_API_KEY"))

def chunk_text(text, chunk_size=1000,overlap=200):
    chunks = []
    start = 0

    while start < len(text):
        end =  start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    
    return chunks

def get_embeddings(text_chunks):
    embeddings = []

    for chunk in text_chunks:
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=chunk
        )
        embeddings.append(response.data[0].embedding)
    
    return np.array(embeddings, dtype="float32")

def build_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

def retrieve_relevant_chunks(question, text_chunks, index, top_k=3):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=question
    )

    question_embedding = np.array(
        [response.data[0].embedding], dtype="float32"
    )

    distances, indices = index.search(question_embedding, top_k)

    return [text_chunks[i] for i in indices[0]]

def answer_question(question, relevant_chunks):
    context = "\n\n".join(relevant_chunks)

    prompt = f"""
Answer the question using only the context below.

Context:
{context}

Question:
{question}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Answer based only on context."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    return response.choices[0].message.content.strip()