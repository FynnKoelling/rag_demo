import json
import os
from pathlib import Path
import time
import chromadb
from sentence_transformers import SentenceTransformer
import streamlit as st

root_directory = (
    Path.cwd().parent if Path.cwd().name == "vector_db" else Path.cwd()
)
os.chdir(root_directory)

st.set_page_config(page_title="Enterprise RAG Demo", layout="wide")



st.title("Enterprise RAG Demo")
st.caption(
    "A step-by-step guide showing how internal PDF documents are prepared, protected by "
    "user roles, and searched by meaning rather than exact keywords."
)


@st.cache_data
def load_json_artifact(relative_path: str):
    path = Path(relative_path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def load_retrieval_components():
    embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    vector_client = chromadb.PersistentClient(path="vector_db/chroma_db")
    doc_collection = vector_client.get_collection(name="rag_docs")
    return embedding_model, doc_collection


acl_data = load_json_artifact("documents/acl.json")
parse_data = load_json_artifact("artifacts/01_parse_pdf.json")
chunk_data = load_json_artifact("artifacts/02_chunk_pdf.json")
vector_sample = load_json_artifact("artifacts/03_vector_db.json")

# ---------------------------------------------------------
# Introduction & Guided Overview
# ---------------------------------------------------------
st.info(
    "**What is this demo about?**\n\n"
    "Companies store policies, governance procedures, and operational guidelines across many PDF "
    "documents. Traditional search only finds exact words—so searching for *'How are board "
    "meetings scheduled?'* might miss a section titled *'Audit Committee Meeting Process'*. "
    "At the same time, not every employee is allowed to see every document.\n\n"
    "**How this guide works:**\n"
    "This page walks you through **four practical steps**—no prior AI or database knowledge required. "
    "Although the underlying search index covers **five internal handbook PDFs**, Steps 1–3 follow "
    "one concrete example (`content_handbook_board-meetings.pdf`, restricted to `manager`) from raw "
    "PDF to searchable numbers, before Step 4 lets you run live searches across the index."
)

docs_overview = [
    {
        "Document File": "`content_handbook_company_operating-principles.pdf`",
        "Topic / Title": "Operating Principles",
        "Allowed Roles": ":green-badge[employee] :blue-badge[manager] :violet-badge[hr] :red-badge[admin]",
        "Notes": "Open to all roles",
    },
    {
        "Document File": "`content_handbook_people-policies.pdf`",
        "Topic / Title": "People Policies",
        "Allowed Roles": ":green-badge[employee] :blue-badge[manager] :violet-badge[hr] :red-badge[admin]",
        "Notes": "Open to all roles",
    },
    {
        "Document File": "`content_handbook_finance_accounts-payable.pdf`",
        "Topic / Title": "Accounts Payable",
        "Allowed Roles": ":blue-badge[manager] :violet-badge[hr]",
        "Notes": "Restricted to :blue-badge[manager] & :violet-badge[hr]",
    },
    {
        "Document File": "`content_handbook_board-meetings.pdf`",
        "Topic / Title": "Board of Directors and Corporate Governance",
        "Allowed Roles": ":blue-badge[manager]",
        "Notes": "Restricted to :blue-badge[manager] *(walkthrough example)*",
    },
    {
        "Document File": "`content_handbook_engineering_gitlab-com_policies_disaster-recovery.pdf`",
        "Topic / Title": "Disaster Recovery of GitLab.com",
        "Allowed Roles": ":red-badge[admin]",
        "Notes": "Restricted to :red-badge[admin]",
    },
]

with st.expander("Overview of All 5 Indexed Documents & Role Permissions"):
    st.write(
        "Every document in the system is assigned one or more user roles (`employee`, `manager`, "
        "`hr`, `admin`). When a user searches, the system automatically hides documents their role "
        "is not permitted to view."
    )
    st.table(docs_overview, border="horizontal", hide_index=True)

st.divider()

# ---------------------------------------------------------
# 1. Source Document & Access Control Policy
# ---------------------------------------------------------

st.header("Step 1: Start with a Source PDF & Define Who May Read It")
st.write(
    "**Why this step is needed:** Raw PDF files are designed for human reading, not automated "
    "search, and they do not carry company permission rules on their own. Before processing any "
    "text, we pair each PDF with an explicit access-control entry in `acl.json` (Access Control List)."
)
st.write(
    "**What you see below:** On the left is our example source document "
    "`content_handbook_board-meetings.pdf` (6 pages covering Board and Committee procedures). "
    "On the right is its permission rule in `acl.json`, which links the filename to a unique "
    "`doc_id` and restricts access exclusively to the `manager` role."
)

st.space()

doc_col, acl_col = st.columns([1.15, 1], gap="medium")

with doc_col:
    with st.container(border=True):
        st.subheader("Example Source PDF")
        st.caption("content_handbook_board-meetings.pdf (6 pages)")
        pdf_path = Path("documents/content_handbook_board-meetings.pdf")
        if pdf_path.exists():
            pdf_bytes = pdf_path.read_bytes()
            st.download_button(
                label="Download Source PDF",
                data=pdf_bytes,
                file_name=pdf_path.name,
                mime="application/pdf",
            )
            if hasattr(st, "pdf"):
                st.pdf(pdf_bytes, height=453)
            else:
                st.info(
                    "Source PDF is stored in documents/. Use the download button above to "
                    "open the file locally."
                )
        else:
            st.warning("Source PDF documents/content_handbook_board-meetings.pdf not found.")

with acl_col:
    with st.container(border=True):
        st.subheader("Access Permission Rule (`acl.json`)")
        st.caption("Maps the document ID to allowed user roles")
        if acl_data:
            doc_policy = acl_data.get("content_handbook_board-meetings.pdf")
            if doc_policy:
                st.json(doc_policy)
            with st.expander("Show complete `acl.json` for all 5 documents"):
                with st.container(height=240, border=False):
                    st.json(acl_data)
        else:
            st.warning("documents/acl.json not found.")

st.divider()

# ---------------------------------------------------------
# 2. Document Parsing & Chunking
# ---------------------------------------------------------
st.header("Step 2: Extract Plain Text & Split It into Searchable Passages (Chunks)")
st.write(
    "**Why this step is needed:** A 6-page PDF (~19,700 characters) is too long to search as one "
    "single block—if a user asks a specific question, we want to pinpoint the exact paragraph rather "
    "than hand back the entire manual. Therefore, we break the document into smaller, overlapping "
    "text passages called **chunks**."
)
st.markdown(
    "**How the two files below work:**\n"
    "1. **Parsing:** Extracts the plain text from the PDF and attaches "
    "document-level details (title, page count, character count) plus boolean role flags "
    "(`employee: false`, `manager: true`, etc.) so permissions travel with the data.\n"
    "2. **Chunking:** Splits that text into smaller passages (~700–800 "
    "characters each) and records `chunk_id`, `chunk_index`, and `pages_in_chunk`. Keeping page "
    "numbers on every chunk ensures that search results can point back to the exact PDF page."
)

st.space()

st.caption(
    "Note: Step execution here is simulated for interactive walkthrough purposes by loading "
    "precomputed JSON artifacts after a short processing delay."
)

if "parsed_done" not in st.session_state:
    st.session_state.parsed_done = False
if "chunked_done" not in st.session_state:
    st.session_state.chunked_done = False

parse_col, chunk_col = st.columns(2, gap="medium")

with parse_col:
    with st.container(border=True):
        st.subheader("2a. Extracted Full Text")
        if st.button("Run Simulated Parse", key="btn_parse"):
            with st.spinner("Simulating PDF text extraction and metadata enrichment..."):
                time.sleep(2)
            st.session_state.parsed_done = True

        if st.session_state.parsed_done:
            if parse_data:
                m1, m2, m3 = st.columns(3)
                m1.metric("Pages", parse_data.get("doc_page_count", "-"))
                m2.metric("Characters", parse_data.get("doc_char_count", "-"))
                m3.metric("Allowed Roles", ", ".join(parse_data.get("allowed_roles", [])))
                with st.expander("Inspect Document Metadata & Raw Extracted Text"):
                    with st.container(height=260, border=False):
                        meta_only = {k: v for k, v in parse_data.items() if k != "text"}
                        st.json(meta_only)
                        st.write("Extracted Text Preview (first 1,200 characters)")
                        st.write(parse_data.get("text", "")[:1200])
            else:
                st.warning("`01_parse_pdf.json` was not found.")
        else:
            st.info("Click **Run Simulated Parse** to inspect the extracted text and metadata.")

with chunk_col:
    with st.container(border=True):
        st.subheader("2b. Split Passages")
        if st.button("Run Simulated Chunking", key="btn_chunk"):
            with st.spinner("Simulating page-aware text chunking..."):
                time.sleep(2)
            st.session_state.chunked_done = True

        if st.session_state.chunked_done:
            if chunk_data:
                st.write(f"Example chunks shown from artifact: **{len(chunk_data)}**")
                for chunk_key, item in chunk_data.items():
                    with st.expander(
                        f"{chunk_key}: `{item.get('chunk_id')}` | Pages: `{item.get('pages_in_chunk')}` | "
                        f"{item.get('chunk_char_count')} characters"
                    ):
                        with st.container(height=260, border=False):
                            st.write(item.get("text", ""))
            else:
                st.warning("`02_chunk_pdf.json` was not found.")
        else:
            st.info("Click **Run Simulated Chunking** to inspect the resulting chunks.")

st.divider()

# ---------------------------------------------------------
# 3. Embeddings & Vector Store Representation
# ---------------------------------------------------------
st.header("Step 3: Convert Chunks into Numbers (Embeddings) & Store in ChromaDB")
st.write(
    "**Why this step is needed:** Computers cannot directly compare the *meaning* of two sentences "
    "using raw letters alone. An **embedding model** (`sentence-transformers/all-MiniLM-L6-v2`) "
    "translates each text chunk into a list of **384 numbers** (a vector) that captures its topic "
    "and semantic meaning. Passages with similar meanings produce similar number patterns."
)
st.write(
    "**What gets stored:** Each record in **ChromaDB** (our vector database) "
    "combines three pieces: the **384-number embedding**, the **original chunk text**, and the "
    "**metadata** (document title, page number, and role permissions). Below is one complete "
    "database entry for `doc_board_meetings_c0000`."
)

st.space()

st.caption(
    "Note: Step execution here is simulated for interactive walkthrough purposes by loading "
    "precomputed JSON artifacts after a short processing delay."
)

if "embedded_done" not in st.session_state:
    st.session_state.embedded_done = False
if "loaded_vdb_done" not in st.session_state:
    st.session_state.loaded_vdb_done = False

embed_col, vdb_col = st.columns(2, gap="medium")

with embed_col:
    with st.container(border=True):
        st.subheader("3a. Generate Embeddings")
        if st.button("Run Simulated Embed", key="btn_embed"):
            with st.spinner("Simulating embedding vector calculation..."):
                time.sleep(2)
            st.session_state.embedded_done = True

        if st.session_state.embedded_done:
            if vector_sample:
                vec_values = vector_sample.get("embeddings", [])
                st.metric("Numbers per Vector", len(vec_values) if vec_values else "-")
                with st.expander("Inspect Embedding Vector Sample"):
                    with st.container(height=260, border=False):
                        st.write("**Original Chunk Text:**", vector_sample.get("documents", ""))
                        st.write("**First 12 of 384 Embedding Numbers:**", vec_values[:12])
            else:
                st.warning("`03_vector_db.json` was not found.")
        else:
            st.info("Click **Run Simulated Embed** to view the simulated embedding output.")

with vdb_col:
    with st.container(border=True):
        st.subheader("3b. Load into Vector DB")
        if st.button("Run Simulated Load into Vector DB", key="btn_vdb"):
            with st.spinner("Simulating upsert/load into persisted ChromaDB..."):
                time.sleep(2)
            st.session_state.loaded_vdb_done = True

        if st.session_state.loaded_vdb_done:
            if vector_sample:
                st.metric("Stored Record ID", vector_sample.get("id", "-"))
                with st.expander("Inspect Stored Vector Record"):
                    with st.container(height=260, border=False):
                        st.json(vector_sample)
            else:
                st.warning("`03_vector_db.json` was not found.")
        else:
            st.info("Click **Run Simulated Load into Vector DB** to inspect the stored record.")

st.divider()

# ---------------------------------------------------------
# 4. Similarity Search with Role Filtering
# ---------------------------------------------------------
st.header("Step 4: Try Role-Filtered Similarity Search")
st.markdown(
    "**What happens when you click Search:**\n"
    "1. **Role Filter First:** ChromaDB checks your selected **User Role** and keeps only chunks "
    "where that role is `true` (for example, `manager: true`). Unauthorized documents are excluded "
    "before ranking even begins.\n"
    "2. **Question to Numbers:** Your search question is converted into a 384-number vector using "
    "the exact same `all-MiniLM-L6-v2` model from Step 3.\n"
    "3. **Distance Ranking:** ChromaDB measures the mathematical **distance** between your "
    "question vector and every allowed chunk vector, returning the **Top-K** closest matches "
    "(**lower distance = closer semantic match**)."
)

with st.expander("Important Notes: Off-Topic Queries, Costs & Where This Demo Can Go Next"):
    st.markdown(
        "**1. Similarity search always returns top-K matches—even for words like `'banana'`:**\n"
        "Because vector search ranks points in embedding space by closest distance, it does not "
        "automatically say *'This isn't in the handbook'*—it simply hands back the closest `Top-K` "
        "chunks allowed for your role. That is why **document-specific questions** (about board "
        "schedules, committee attendees, operating principles, people policies, invoices, or "
        "disaster recovery) produce meaningful results in this demo, whereas unrelated queries "
        "like `'banana'` only return weak, off-topic matches.\n\n"
        "**2. How an LLM helps—and why this demo uses ChromaDB without one:**\n"
        "In a full RAG system, an **LLM (Large Language Model)** reads the retrieved chunks and "
        "writes a direct, human-style answer instead of showing raw passages. However, calling "
        "hosted LLMs costs money per token/request (and requires API keys or quotas), whereas "
        "running a local embedding model and ChromaDB here costs nothing extra and stays "
        "completely deterministic.\n\n"
        "**3. Outlook—Multimodal LLMs, Hybrid Search & Agentic RAG:**\n"
        "- **Hybrid Search:** Combines semantic vector search with exact keyword/lexical matching "
        "(such as BM25) so exact terms, IDs, or policy names are never missed.\n"
        "- **Multimodal LLMs:** Can inspect visual layouts, tables, charts, or diagrams directly "
        "inside PDFs instead of relying only on extracted plain text.\n"
        "- **Agentic RAG:** Allows a workflow or agent to check relevance, refine queries, call "
        "tools, or verify permissions dynamically across multi-step tasks."
    )

st.space()

st.caption(
    "Tip to test access control: Search for *'How often does the Audit Committee meet?'* with role "
    "`manager` (returns results from Board Meetings), then switch the role to `employee` (the "
    "restricted Board Meetings document is filtered out)."
)

search_query = st.text_input(
    "Enter your question",
    placeholder="e.g., How often does the Audit Committee meet and who attends?",
)

role_col, topk_col, action_col = st.columns([1.2, 1.2, 0.8])
with role_col:
    selected_role = st.selectbox(
        "User Role",
        options=["employee", "manager", "hr", "admin"],
        index=1,
    )
with topk_col:
    top_k = st.slider("Top-K Results (number of passages)", min_value=1, max_value=5, value=3)
with action_col:
    st.write("")
    st.write("")
    search_clicked = st.button("Search", type="primary", use_container_width=True)

if search_clicked or search_query:
    if not search_query.strip():
        st.info("Type a question in the search box above and click Search.")
    elif not Path("vector_db/chroma_db").exists():
        st.error(
            "ChromaDB directory `vector_db/chroma_db` was not found. "
            "Please build or place the persisted database directory first."
        )
    else:
        try:
            with st.spinner("Searching..."):
                time.sleep(2)
            embedding_model, doc_collection = load_retrieval_components()
            query_embedding = embedding_model.encode([search_query]).tolist()
            results = doc_collection.query(
                query_embeddings=query_embedding,
                n_results=top_k,
                where={selected_role: True},
            )

            ids = results["ids"][0]
            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results.get("distances", [[]])[0]

            st.subheader(f"Top-{top_k} Matching Passages for Role `{selected_role}`")

            if not ids:
                st.warning(
                    f"No authorized passages matched role `{selected_role}`. "
                    "Try switching to a role with broader permissions (such as `manager` or `admin`)."
                )
            else:
                for rank, (chunk_id, doc_text, meta) in enumerate(
                    zip(ids, documents, metadatas), start=1
                ):
                    dist = distances[rank - 1] if rank - 1 < len(distances) else None
                    dist_text = f" | Distance: `{dist:.4f}`" if dist is not None else ""
                    doc_title = meta.get("doc_title", meta.get("doc_id", "Document"))
                    pages = meta.get("pages_in_chunk", "-")

                    with st.container(border=True):
                        st.markdown(
                            f"**#{rank} — `{chunk_id}`** | **{doc_title}** | "
                            f"Pages: `{pages}`{dist_text}"
                        )
                        st.write(doc_text)
                        with st.expander("Inspect Stored Metadata for This Passage"):
                            st.json(meta)
        except Exception as exc:
            st.error(f"Search failed: {exc}")

st.space()
st.divider()
st.space()

with st.expander("Source Attribution & License (CC BY-SA 4.0)"):
    st.write(
        "The source texts used in this demo originate from the GitLab Handbook and are licensed "
        "under Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0): "
        "https://creativecommons.org/licenses/by-sa/4.0/"
    )
    st.write(
        "Modifications & processing: Source PDFs were parsed, split into chunks, embedded, and "
        "indexed into ChromaDB for this interactive demonstration. Any adaptations or shares of "
        "these licensed materials must carry appropriate credit and remain under CC BY-SA 4.0."
    )
    st.write("Accessed on: 2026-12-08 at 18:30")
    st.write("Source URLs:")
    st.code(
        "\n".join(
            [
                "https://handbook.gitlab.com/handbook/people-policies/",
                "https://handbook.gitlab.com/handbook/engineering/gitlab-com/policies/disaster-recovery/",
                "https://handbook.gitlab.com/handbook/company/operating-principles/",
                "https://handbook.gitlab.com/handbook/finance/accounts-payable/",
                "https://handbook.gitlab.com/handbook/board-meetings/",
            ]
        ),
        language="text",
    )
