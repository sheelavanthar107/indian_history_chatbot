
import faiss
import numpy as np

from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from pathlib import Path


# =====================================================
# 1. LOAD PDF FILES
# =====================================================

def load_pdf(pdf_path):

    reader = PdfReader(str(pdf_path))

    pages = []

    for page in reader.pages:

        text = page.extract_text() or ""

        if text.strip():
            pages.append(text)

    full_text = "\n".join(pages).strip()

    if not full_text:
        raise ValueError(
            f"No readable text found in PDF: {pdf_path}"
        )

    return full_text


# =====================================================
# 2. TEXT CHUNKING
# =====================================================

def create_chunks(full_text, chunksize=500, overlap=100):

    if not full_text.strip():
        return []

    if chunksize <= 0:
        raise ValueError("Chunk size must be greater than zero")

    if overlap < 0 or overlap >= chunksize:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size"
        )

    chunks = []

    start = 0

    while start < len(full_text):

        end = start + chunksize

        chunk = full_text[start:end]

        if chunk.strip():
            chunks.append(chunk.strip())

        start = end - overlap

    return chunks


# =====================================================
# 3. BUILD EMBEDDINGS AND FAISS INDEX
# =====================================================

def build_vectors(
    chunks,
    model_name="all-MiniLM-L6-v2"
):

    if not chunks:
        raise ValueError(
            "Cannot create embeddings because chunks are empty"
        )

    embed_model = SentenceTransformer(model_name)

    embed_vectors = embed_model.encode(
        chunks,
        convert_to_numpy=True
    )

    # FAISS requires float32 vectors
    embed_vectors = np.asarray(
        embed_vectors,
        dtype=np.float32
    )

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(embed_vectors)

    # Create FAISS index
    index = faiss.IndexFlatIP(
        embed_vectors.shape[1]
    )

    # Add embeddings
    index.add(embed_vectors)

    return index, embed_model


# =====================================================
# 4. LOAD ALL PDFS AND BUILD DATABASE
# =====================================================

def load_base(pdf_path="history"):

    pdf_folder = Path(pdf_path)

    if not pdf_folder.exists():

        raise FileNotFoundError(
            f"PDF folder not found: {pdf_folder.resolve()}"
        )

    if not pdf_folder.is_dir():

        raise NotADirectoryError(
            f"Expected a folder, but found: {pdf_folder}"
        )

    pdf_files = sorted(pdf_folder.glob("*.pdf"))

    if not pdf_files:

        raise ValueError(
            f"No PDF files found inside {pdf_folder.resolve()}"
        )

    chunks = []

    print("Total PDF files found:", len(pdf_files))

    for pdf in pdf_files:

        print("Reading PDF:", pdf.name)

        try:

            full_text = load_pdf(pdf)

            pdf_chunks = create_chunks(full_text)

            chunks.extend(pdf_chunks)

            print(
                pdf.name,
                "created chunks:",
                len(pdf_chunks)
            )

        except Exception as e:

            print(
                f"Skipping PDF {pdf.name}: {e}"
            )

    print("Total chunks created:", len(chunks))

    if not chunks:

        raise ValueError(
            "No text chunks were created. "
            "Check your PDF files and text extraction."
        )

    index, embed_model = build_vectors(chunks)

    print("FAISS database created successfully!")

    return index, embed_model, chunks


# =====================================================
# 5. RETRIEVE RELEVANT CONTENT
# =====================================================

def retrieve_content(
    question,
    embed_model,
    chunks,
    index,
    num_chunks=3
):

    if not question.strip():

        raise ValueError(
            "Question cannot be blank"
        )

    if num_chunks < 1:

        raise ValueError(
            "Request at least one chunk"
        )

    if not chunks or index.ntotal == 0:

        raise ValueError(
            "The knowledge database is empty"
        )

    # Convert question into embedding
    query_embed = embed_model.encode(
        [question],
        convert_to_numpy=True
    )

    query_embed = np.asarray(
        query_embed,
        dtype=np.float32
    )

    faiss.normalize_L2(query_embed)

    # Search similar vectors
    sim_scores, vec_indices = index.search(
        query_embed,
        min(num_chunks, index.ntotal)
    )

    background = []

    for i in vec_indices[0]:

        if i != -1:

            background.append(chunks[i])

    return "\n\n".join(background)


# =====================================================
# 6. ASK QUESTION USING GROQ
# =====================================================

def ask_rag(
    question,
    embed_model,
    chunks,
    index,
    api_key,
    num_chunks=3,
    model_name="openai/gpt-oss-120b"
):

    if not api_key:

        raise ValueError(
            "Groq API key is missing"
        )

    # Retrieve relevant documents
    background = retrieve_content(
        question,
        embed_model,
        chunks,
        index,
        num_chunks=num_chunks
    )

    if not background.strip():

        return "Sorry, no relevant information was found."

    # Prepare prompt
    prompt = f"""
You are a professional Indian History AI assistant.

Answer the user's question using ONLY the
historical document background provided below.

Instructions:
1. Do not invent facts.
2. Do not assume information that is not provided.
3. If the answer is not available in the documents,
   say: "Information is not available in the provided documents."
4. Give clear and simple explanations.
5. Use bullet points when necessary.

DOCUMENT BACKGROUND:
{background}

USER QUESTION:
{question}

ANSWER:
"""

    # Connect to Groq
    client = Groq(
        api_key=api_key
    )

    # Generate answer
    response = client.chat.completions.create(

        model=model_name,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0.3
    )

    return response.choices[0].message.content
