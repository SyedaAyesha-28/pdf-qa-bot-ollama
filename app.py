"""PDF question-answering demo using LangChain, Chroma, Ollama, and Gradio."""

import os
from pathlib import Path

import gradio as gr
import requests
from langchain.chains import RetrievalQA
from langchain_core.embeddings import Embeddings
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL_ID = os.getenv("OLLAMA_MODEL", "llama3.2")
EMBEDDING_MODEL_ID = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

vector_store = None
indexed_files: list[str] = []


def get_local_models():
    """Create local Ollama clients; no API key or cloud account is needed."""
    llm = Ollama(
        model=MODEL_ID,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2,
    )
    embeddings = OllamaBatchEmbeddings(EMBEDDING_MODEL_ID, OLLAMA_BASE_URL)
    return llm, embeddings


class OllamaBatchEmbeddings(Embeddings):
    """Use Ollama's batch embedding endpoint to avoid one request per chunk."""

    def __init__(self, model: str, base_url: str, progress=None, batch_size: int = 32):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.progress = progress
        self.batch_size = batch_size

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        response = requests.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=300,
        )
        response.raise_for_status()
        vectors = response.json().get("embeddings", [])
        if len(vectors) != len(texts):
            raise RuntimeError("Ollama returned an unexpected number of embeddings.")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        all_vectors = []
        total = len(texts)
        for start in range(0, total, self.batch_size):
            batch = texts[start : start + self.batch_size]
            all_vectors.extend(self._embed_batch(batch))
            if self.progress is not None:
                done = min(start + len(batch), total)
                self.progress(done / max(total, 1), desc=f"Embedding PDF sections ({done}/{total})")
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]


def index_pdfs(files, progress=gr.Progress()):
    """Load uploaded PDF files, split their text, and create a searchable index."""
    global vector_store, indexed_files

    if not files:
        return "Upload one or more PDF files first."

    paths = [Path(item.name if hasattr(item, "name") else item) for item in files]
    docs = []
    try:
        for i, path in enumerate(paths, start=1):
            progress((i - 1) / max(len(paths), 1), desc=f"Reading {path.name}")
            docs.extend(PyPDFLoader(str(path)).load())
        docs = [doc for doc in docs if doc.page_content.strip()]
        if not docs:
            return "I couldn't find readable text in those PDFs. Scanned PDFs need OCR first."

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=900, chunk_overlap=150, add_start_index=True
        )
        chunks = splitter.split_documents(docs)
        embeddings = OllamaBatchEmbeddings(EMBEDDING_MODEL_ID, OLLAMA_BASE_URL, progress)
        vector_store = Chroma.from_documents(chunks, embeddings)
        indexed_files = [path.name for path in paths]
        return f"Indexed {len(paths)} PDF(s) into {len(chunks)} searchable sections: " + ", ".join(indexed_files)
    except Exception as exc:
        vector_store = None
        indexed_files = []
        return f"Could not index the PDFs: {exc}"


def answer_question(question):
    """Retrieve relevant PDF sections and ask the local Ollama model to answer."""
    if not question or not question.strip():
        return "Enter a question about the uploaded documents."
    if vector_store is None:
        return "Upload and index at least one PDF before asking a question."

    try:
        llm, _ = get_local_models()
        qa = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vector_store.as_retriever(search_kwargs={"k": 4}),
            return_source_documents=True,
            chain_type_kwargs={
                "prompt": PromptTemplate(
                    input_variables=["context", "question"],
                    template=(
                        "Answer the question using only the context below. "
                        "If the context does not contain the answer, say you could not find it in the uploaded documents. "
                        "Do not invent facts.

Context:
{context}

Question: {question}
Answer:"
                    ),
                )
            },
        )
        result = qa.invoke({"query": question})
        answer = result["result"].strip()
        sources = []
        for doc in result.get("source_documents", []):
            source = Path(doc.metadata.get("source", "PDF")).name
            page = doc.metadata.get("page")
            label = f"{source}, page {page + 1}" if isinstance(page, int) else source
            if label not in sources:
                sources.append(label)
        if sources:
            answer += "

Sources: " + "; ".join(sources)
        return answer
    except Exception as exc:
        return f"Could not generate an answer: {exc}"


with gr.Blocks(title="PDF Question Answering Bot") as demo:
    gr.Markdown(
        "# Ask questions about your PDFs
"
        "Upload documents and index them, then ask questions answered from their contents. "
        "Answers are generated locally by Ollama on your computer."
    )
    with gr.Row():
        pdf_files = gr.File(
            label="PDF documents", file_count="multiple", file_types=[".pdf"], type="filepath"
        )
    index_button = gr.Button("Load and index PDFs", variant="primary")
    index_status = gr.Markdown("Upload PDFs, then select **Load and index PDFs**.")
    index_button.click(index_pdfs, inputs=pdf_files, outputs=index_status)
    gr.Markdown("## Ask a question")
    question = gr.Textbox(
        label="Question", lines=2, placeholder="What is the main topic of these documents?"
    )
    ask_button = gr.Button("Get answer", variant="primary")
    answer = gr.Textbox(label="Answer and sources", lines=8, interactive=False)
    ask_button.click(answer_question, inputs=question, outputs=answer)
    question.submit(answer_question, inputs=question, outputs=answer)


if __name__ == "__main__":
    share_link = os.getenv("GRADIO_SHARE", "false").lower() in {"1", "true", "yes"}
    demo.launch(
        server_name="0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1",
        server_port=int(os.getenv("PORT", "7860")),
        share=share_link,
    )
