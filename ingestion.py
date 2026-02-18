import os
import fitz
import faiss
import pickle
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

PDF_DIR = "./data"
FAISS_DIR = "./faiss_db"

DISORDER_METADATA = {
    "APA_DSM-5-ADHD.pdf": {
        "disorder": "ADHD",
        "category": "Neurodevelopmental Disorders",
        "icd11": "6A05"
    },
    "APA_DSM-5-Depression-Bereavement-Exclusion.pdf": {
        "disorder": "Major Depressive Disorder",
        "category": "Depressive Disorders",
        "icd11": "6A70"
    },
    "APA_DSM-5-Obsessive-Compulsive-Disorder.pdf": {
        "disorder": "Obsessive Compulsive Disorder",
        "category": "Obsessive-Compulsive and Related Disorders",
        "icd11": "6B20"
    },
    "APA_DSM-5-PTSD.pdf": {
        "disorder": "PTSD",
        "category": "Trauma and Stressor-Related Disorders",
        "icd11": "6B40"
    },
    "APA_DSM-5-Substance-Use-Disorder.pdf": {
        "disorder": "Substance Use Disorder",
        "category": "Substance-Related Disorders",
        "icd11": "6C40"
    },
}


def load_pdfs():
    documents = []
    for filename, metadata in DISORDER_METADATA.items():
        filepath = os.path.join(PDF_DIR, filename)
        if not os.path.exists(filepath):
            print(f"⚠️  Skipping (not found): {filename}")
            continue
        pdf = fitz.open(filepath)
        full_text = ""
        for page in pdf:
            full_text += page.get_text()
        pdf.close()
        if not full_text.strip():
            print(f"⚠️  No text extracted from {filename}")
            continue
        doc = Document(
            page_content=full_text,
            metadata={
                "source": filename,
                "disorder": metadata["disorder"],
                "category": metadata["category"],
                "icd11_code": metadata["icd11"],
            }
        )
        documents.append(doc)
        print(f"✅ Loaded: {filename}")
    return documents


def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(documents)
    print(f"\n📄 Total chunks: {len(chunks)}")
    return chunks


def get_embedding(text: str) -> list:
    response = client.models.embed_content(
        model="models/gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
    )
    return response.embeddings[0].values


def ingest_to_faiss(chunks):
    os.makedirs(FAISS_DIR, exist_ok=True)

    print("\n🔄 Embedding chunks with Gemini...")

    embeddings = []
    texts = []
    metadatas = []

    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk.page_content)
        embeddings.append(embedding)
        texts.append(chunk.page_content)
        metadatas.append(chunk.metadata)

        if (i + 1) % 10 == 0:
            print(f"  Embedded {i + 1}/{len(chunks)} chunks...")

    dimension = len(embeddings[0])
    index = faiss.IndexFlatIP(dimension)

    vectors = np.array(embeddings).astype("float32")
    faiss.normalize_L2(vectors)
    index.add(vectors)

    faiss.write_index(index, os.path.join(FAISS_DIR, "index.faiss"))
    with open(os.path.join(FAISS_DIR, "metadata.pkl"), "wb") as f:
        pickle.dump({"texts": texts, "metadatas": metadatas}, f)

    print(f"\n🚀 Successfully ingested {len(chunks)} chunks into FAISS!")


if __name__ == "__main__":
    print("=== Starting DSM Fact Sheet Ingestion ===\n")
    docs = load_pdfs()
    if docs:
        chunks = chunk_documents(docs)
        ingest_to_faiss(chunks)