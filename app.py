import os
from pathlib import Path
import chromadb
from huggingface_hub import InferenceClient
from sentence_transformers import SentenceTransformer
import streamlit as st

root_directory = Path.cwd().parent if Path.cwd().name == "vector_db" else Path.cwd()
os.chdir(root_directory)

st.set_page_config(page_title="Enterprise RAG Demo", layout="centered")
st.title("Enterprise RAG Demo")

@st.cache_resource
def load_resources():
    embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    chromadb_client = chromadb.PersistentClient(path="vector_db/chroma_db")
    chromadb_collection = chromadb_client.get_collection(name="rag_docs")
    return embedding_model, chromadb_collection

model, collection = load_resources()

with st.sidebar:
    role = st.selectbox("Select role", ["employee", "manager", "hr", "admin"])
    top_k = st.slider("# chunks (Top-K)", min_value=1, max_value=5, value=3)
    hf_token = st.text_input("Hugging Face API Key (optional)", type="password")
    hf_model = st.text_input("HF Chat-Modell", value="Qwen/Qwen2.5-7B-Instruct")

query = st.chat_input("Ask a question about the company documents:")

if query:
    with st.chat_message("user"):
        st.write(query)

    query_vec = model.encode([query]).tolist()
    results = collection.query(
        query_embeddings=query_vec,
        n_results=top_k,
        where={role: True},
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    context_blocks = []
    for doc, meta in zip(docs, metas):
        title = meta.get("doc_title", meta.get("doc_id", "Dokument"))
        pages = meta.get("pages_in_chunk", "")
        context_blocks.append(f"[{title} | Seiten: {pages}]\n{doc}")

    context_text = "\n\n---\n\n".join(context_blocks)

    system_msg = (
        "Beantworte die Frage ausschließlich auf Basis des Kontexts. "
        "Nenne am Ende kurz Dokumenttitel und Seitenzahlen. "
        "Wenn die Antwort nicht im Kontext steht, sage klar, dass keine Information vorliegt."
    )
    user_msg = f"Kontext:\n{context_text}\n\nFrage:\n{query}"

    with st.chat_message("assistant"):
        if not docs:
            st.warning(f"Keine freigegebenen Dokumente für Rolle '{role}' gefunden.")
        elif hf_token:
            hf_client = InferenceClient(token=hf_token)
            resp = hf_client.chat_completion(
                model=hf_model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=500,
                temperature=0.2,
            )
            st.write(resp.choices[0].message.content)
        else:
            st.info("Kein Hugging Face API Key gesetzt – zeige Retrieval-Treffer ohne LLM:")
            for block in context_blocks:
                st.markdown(f"```text\n{block}\n```")

        with st.expander("Debug: RBAC-Treffer & Prompt"):
            st.write("Rolle:", role)
            st.write("Modell:", hf_model)
            st.json(metas)
            st.code(f"SYSTEM:\n{system_msg}\n\nUSER:\n{user_msg}")
