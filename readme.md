# Enterprise RAG Demo

**Live App:** [https://ragdemo-fynnkoelling.streamlit.app/](https://ragdemo-fynnkoelling.streamlit.app/)

An interactive Streamlit walkthrough showing how internal PDF documents are prepared, protected with role-based access control (RBAC), and searched by semantic similarity without requiring an LLM API key or paid LLM calls.

## Overview

The demo walks non-technical users through four steps:

1. **Source PDF & Access Policy (`documents/acl.json`):** Pairs source PDFs with role permissions (`employee`, `manager`, `hr`, `admin`). Steps 1–3 use `content_handbook_board-meetings.pdf` (restricted to `manager`) as a concrete example.
2. **Text Extraction & Chunking (`artifacts/01_parse_pdf.json`, `artifacts/02_chunk_pdf.json`):** Extracts plain text with document metadata and splits it into page-aware chunks.
3. **Embeddings & Vector Database (`artifacts/03_vector_db.json`, `vector_db/chroma_db`):** Encodes chunks into 384-dimensional vectors using `sentence-transformers/all-MiniLM-L6-v2` and stores them in a persistent ChromaDB collection (`rag_docs`).
4. **Role-Filtered Similarity Search:** Filters chunks by the selected user role first, embeds the search query, and ranks the Top-K closest passages by vector distance.

## Project Structure

```text
.
├── app.py
├── .streamlit/
│   └── config.toml
├── documents/
│   ├── acl.json
│   ├── content_handbook_board-meetings.pdf
│   ├── content_handbook_company_operating-principles.pdf
│   ├── content_handbook_engineering_gitlab-com_policies_disaster-recovery.pdf
│   ├── content_handbook_finance_accounts-payable.pdf
│   └── content_handbook_people-policies.pdf
├── artifacts/
│   ├── 01_parse_pdf.json
│   ├── 02_chunk_pdf.json
│   └── 03_vector_db.json
└── vector_db/
    └── chroma_db/
    └── embeddings.ipynb/
```

## Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data Preparation (`embeddings.ipynb`)

The actual ingestion pipeline—parsing the source PDFs, attaching role permissions from `documents/acl.json`, chunking the text, generating embeddings, and building the persisted ChromaDB index (`vector_db/chroma_db`) as well as the JSON walkthrough artifacts (`artifacts/`)—is implemented in `embeddings.ipynb`.

`app.py` reads these precomputed artifacts for the interactive tutorial steps and runs live similarity queries against the persisted ChromaDB collection.

## Source Attribution & License (CC BY-SA 4.0)

The handbook source texts used in this demo originate from the GitLab Handbook and are licensed under **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**: <https://creativecommons.org/licenses/by-sa/4.0/>

* **Accessed:** 2026-12-08 at 18:30
* **Modifications & Processing:** The source PDFs were parsed, split into chunks, embedded, and indexed into ChromaDB for this interactive demonstration. Any adaptations or redistributions of these licensed materials must include appropriate attribution and remain under **CC BY-SA 4.0**.

### Source URLs

* <https://handbook.gitlab.com/handbook/people-policies/>
* <https://handbook.gitlab.com/handbook/engineering/gitlab-com/policies/disaster-recovery/>
* <https://handbook.gitlab.com/handbook/company/operating-principles/>
* <https://handbook.gitlab.com/handbook/finance/accounts-payable/>
* <https://handbook.gitlab.com/handbook/board-meetings/>
