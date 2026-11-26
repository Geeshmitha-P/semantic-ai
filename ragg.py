
import os
import faiss
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv

# -------------------------------
# 1. CONFIGURATION
# -------------------------------

load_dotenv()

API_KEY = os.getenv("api")

if not API_KEY:
    raise ValueError("Please set GEMINI_API_KEY in your .env file")

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-2.5-flash"

# Change this to your actual PDF filename
PDF_PATH = r"C:\your_file.pdf"

# -------------------------------
# 2. LOAD PDF
# -------------------------------

def load_pdf(pdf_path):
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text() or ""
        text += page_text + "\n"

    if not text.strip():
        raise ValueError("No readable text found in PDF.")

    return text


# -------------------------------
# 3. TEXT CHUNKING
# -------------------------------

def split_text(text, chunk_size=700, overlap=100):
    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# -------------------------------
# 4. LOAD EMBEDDING MODEL
# -------------------------------

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# -------------------------------
# 5. CREATE VECTOR DATABASE
# -------------------------------

def create_vector_database(chunks):

    embeddings = embedding_model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index


# -------------------------------
# 6. SEMANTIC SEARCH
# -------------------------------

def semantic_search(question, chunks, index, top_k=4):

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    scores, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            results.append({
                "text": chunks[idx],
                "score": float(score)
            })

    return results


# -------------------------------
# 7. GEMINI QUESTION ANSWERING
# -------------------------------

def generate_answer(question, context):

    prompt = f"""
    You are a Semantic Question Answering Assistant.

    Answer the question using ONLY the context below.

    If the answer is not available in the context,
    clearly say:
    "The answer is not available in the PDF."

    Do not invent facts.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER:
    """

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text


# -------------------------------
# 8. MAIN PROGRAM
# -------------------------------

def main():

    print("\nSEMANTIC QA LLM")
    print("-----------------------------")

    print("Reading PDF...")

    text = load_pdf(PDF_PATH)

    print("Splitting document...")

    chunks = split_text(text)

    print("Creating semantic embeddings...")

    index = create_vector_database(chunks)

    print("\nPDF successfully processed!")
    print("Total chunks:", len(chunks))

    print("\nAsk questions about your PDF.")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nEnter your question: ")

        if question.lower().strip() == "exit":
            print("Thank you!")
            break

        if not question.strip():
            continue

        print("\nSearching relevant information...")

        results = semantic_search(
            question,
            chunks,
            index
        )

        context = "\n\n".join(
            result["text"] for result in results
        )

        print("\nGenerating answer...")

        answer = generate_answer(question, context)

        print("\nANSWER:")
        print("-----------------------------")
        print(answer)
        print("-----------------------------")


if __name__ == "__main__":
    main()
