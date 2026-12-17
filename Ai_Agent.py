
import os
import re
import uuid
import tempfile

import ollama
import chromadb

from pypdf import PdfReader

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from pydantic import BaseModel, Field


# ==========================================
# 1. INITIALIZE FASTAPI
# ==========================================

app = FastAPI(
    title="Advanced RAG with Query Routing",
    description="RAG using Ollama, FastAPI and ChromaDB",
    version="1.0"
)


# ==========================================
# 2. OLLAMA MODELS
# ==========================================

LLM_MODEL = "llama3.2:latest"
EMBED_MODEL = "nomic-embed-text:latest"


# ==========================================
# 3. INITIALIZE CHROMADB
# ==========================================

client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Create three separate collections

hr_collection = client.get_or_create_collection(
    name="hr_documents"
)

technical_collection = client.get_or_create_collection(
    name="technical_documents"
)

finance_collection = client.get_or_create_collection(
    name="finance_documents"
)


# Map department names to collections

collections = {
    "hr": hr_collection,
    "technical": technical_collection,
    "finance": finance_collection
}


# ==========================================
# 4. PDF TEXT EXTRACTION
# ==========================================

def extract_text(pdf_path):

    reader = PdfReader(pdf_path)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# ==========================================
# 5. TEXT CLEANING
# ==========================================

def clean_text(text):

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# 6. TEXT CHUNKING
# ==========================================

def create_chunks(text, chunk_size=500, overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ==========================================
# 7. GENERATE OLLAMA EMBEDDINGS
# ==========================================

def generate_embeddings(texts):

    response = ollama.embed(
        model=EMBED_MODEL,
        input=texts
    )

    return response["embeddings"]


# ==========================================
# 8. INGEST PDF INTO DEPARTMENT COLLECTION
# ==========================================

def ingest_pdf(pdf_path, filename, department):

    text = extract_text(pdf_path)

    text = clean_text(text)

    if not text:

        raise ValueError(
            "No extractable text found in PDF."
        )

    chunks = create_chunks(text)

    if not chunks:

        raise ValueError(
            "No text chunks created."
        )

    # Generate embeddings

    embeddings = generate_embeddings(chunks)

    # Generate unique document ID

    document_id = str(uuid.uuid4())

    # Generate unique chunk IDs

    ids = [
        str(uuid.uuid4())
        for _ in chunks
    ]

    # Select the correct collection

    collection = collections[department]

    # Store documents and embeddings

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=[
            {
                "source": filename,
                "department": department,
                "document_id": document_id,
                "chunk_index": i
            }
            for i in range(len(chunks))
        ]
    )

    return {
        "filename": filename,
        "department": department,
        "document_id": document_id,
        "chunks_created": len(chunks)
    }


# ==========================================
# 9. LLM-BASED QUERY CLASSIFIER
# ==========================================

def classify_query(question):

    prompt = f"""
You are an intelligent query classification system.

Classify the user's question into exactly ONE category.

HR:
Employee policies, annual leave, salary,
attendance, recruitment and benefits.

TECHNICAL:
Python, Java, programming, Docker, APIs,
databases, AI, ML and software documentation.

FINANCE:
Revenue, profit, expenses, budget,
accounts and financial reports.

User question:
{question}

Return ONLY one of these words:
HR
TECHNICAL
FINANCE
"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    result = response["message"]["content"].strip().upper()

    # Identify the department from the LLM response

    match = re.search(
        r"\b(HR|TECHNICAL|FINANCE)\b",
        result
    )

    if not match:

        raise ValueError(
            f"Unable to classify query: {result}"
        )

    department = match.group(1).lower()

    return department


# ==========================================
# 10. RETRIEVE RELEVANT DOCUMENTS
# ==========================================

def retrieve_documents(question, department):

    collection = collections[department]

    # Check whether collection contains documents

    total_chunks = collection.count()

    if total_chunks == 0:

        raise ValueError(
            f"No documents uploaded in {department} collection."
        )

    # Generate query embedding

    query_embedding = generate_embeddings(
        [question]
    )[0]

    # Retrieve top 3 relevant chunks

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(3, total_chunks),
        include=["documents", "metadatas", "distances"]
    )

    documents = results["documents"][0]

    metadatas = results["metadatas"][0]

    return documents, metadatas


# ==========================================
# 11. GENERATE ANSWER USING OLLAMA
# ==========================================

def generate_answer(question, documents, metadatas):

    if not documents:

        return "Information not found in documents."

    context = ""

    for index, document in enumerate(documents):

        source = metadatas[index].get(
            "source",
            "Unknown"
        )

        context += f"""
Source: {source}

Content:
{document}

"""

    prompt = f"""
You are an intelligent company knowledge assistant.

Answer the user's question using ONLY the provided context.

Do not make up information.

If the answer is not available in the context,
say:
"Information not found in uploaded documents."

Context:
{context}

Question:
{question}

Answer:
"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


# ==========================================
# 12. PYDANTIC REQUEST MODEL
# ==========================================

class QueryRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )


# ==========================================
# 13. HOME ENDPOINT
# ==========================================

@app.get("/")

def home():

    return {
        "message": "Advanced RAG with Query Routing",
        "llm_model": LLM_MODEL,
        "embedding_model": EMBED_MODEL,
        "available_departments": [
            "hr",
            "technical",
            "finance"
        ]
    }


# ==========================================
# 14. UPLOAD ENDPOINT
# POST /upload/{department}
# ==========================================

@app.post("/upload/{department}")

async def upload_documents(
    department: str,
    files: list[UploadFile] = File(...)
):

    department = department.lower().strip()

    # Validate department

    if department not in collections:

        raise HTTPException(
            status_code=400,
            detail="Invalid department. Use hr, technical or finance."
        )

    uploaded_documents = []

    failed_documents = []

    for file in files:

        temp_path = None

        try:

            if not file.filename or not file.filename.lower().endswith(".pdf"):

                raise ValueError(
                    "Only PDF files are supported."
                )

            content = await file.read()

            if not content.startswith(b"%PDF-"):

                raise ValueError(
                    "Invalid PDF file."
                )

            # Create temporary PDF file

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(content)

                temp_path = temp_file.name

            # Ingest PDF into selected collection

            result = ingest_pdf(
                temp_path,
                file.filename,
                department
            )

            uploaded_documents.append(result)

        except Exception as e:

            failed_documents.append({
                "filename": file.filename,
                "error": str(e)
            })

        finally:

            await file.close()

            if temp_path and os.path.exists(temp_path):

                os.remove(temp_path)

    if not uploaded_documents:

        raise HTTPException(
            status_code=400,
            detail={
                "message": "No documents uploaded successfully.",
                "failed_documents": failed_documents
            }
        )

    return {
        "message": "Documents uploaded successfully",
        "department": department,
        "successful_uploads": len(uploaded_documents),
        "failed_uploads": len(failed_documents),
        "uploaded_documents": uploaded_documents,
        "failed_documents": failed_documents
    }


# ==========================================
# 15. QUERY ROUTER ENDPOINT
# POST /query-router
# ==========================================

@app.post("/query-router")

def query_router(request: QueryRequest):

    question = request.question

    try:

        # STEP 1: CLASSIFY THE QUERY

        department = classify_query(question)

        # STEP 2: SELECT THE COLLECTION

        collection = collections[department]

        # STEP 3: RETRIEVE RELEVANT DOCUMENTS

        documents, metadatas = retrieve_documents(
            question,
            department
        )

        # STEP 4: GENERATE ANSWER

        answer = generate_answer(
            question,
            documents,
            metadatas
        )

        # STEP 5: PREPARE SOURCE DETAILS

        sources = []

        for index, document in enumerate(documents):

            sources.append({
                "filename": metadatas[index].get("source"),
                "department": metadatas[index].get("department"),
                "chunk_index": metadatas[index].get("chunk_index"),
                "content": document
            })

        # STEP 6: RETURN FINAL RESPONSE

        return {
            "question": question,
            "classified_department": department,
            "selected_collection": collection.name,
            "retrieved_chunks": len(documents),
            "sources": sources,
            "answer": answer
        }

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ==========================================
# 16. RUN FASTAPI
# ==========================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
