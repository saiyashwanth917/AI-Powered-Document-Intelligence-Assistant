import os
import html
import textwrap
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.document_loader import extract_documents
from src.rag_engine import DocumentRAG


# =========================================================
# 1. CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env", override=False)

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GENERATION_MODEL = os.getenv(
    "GEMINI_MODEL", "gemini-3.5-flash-lite"
).strip()
EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
).strip()

st.set_page_config(
    page_title="IntelliDocs AI | Document Intelligence",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# 2. HTML HELPER
# Use st.html rather than st.markdown for raw HTML.
# =========================================================

def render_html(content: str) -> None:
    st.html(textwrap.dedent(content).strip())


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --ink: #17243a;
    --muted: #526176;
    --line: #dce3ed;
    --blue: #2857e8;
    --blue-hover: #1d46c7;
    --canvas: #f3f6fb;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: var(--ink);
}
.stApp { background: var(--canvas); }
[data-testid="stHeader"] { background: rgba(243,246,251,.98); }
[data-testid="stSidebar"] { background: #fff; border-right: 1px solid var(--line); }
.block-container { max-width: 1380px; padding-top: 1.6rem; padding-bottom: 3rem; }

h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--ink) !important;
    letter-spacing: -.025em;
}
h1 { font-size: 2.35rem !important; font-weight: 800 !important; }
h2 { font-size: 1.45rem !important; font-weight: 750 !important; }
h3 { font-size: 1.15rem !important; font-weight: 750 !important; }
p, label, [data-testid="stMarkdownContainer"] p { color: #34445a; }

.hero {
    background: linear-gradient(115deg, #14233f 0%, #1d3973 58%, #2857e8 100%);
    border-radius: 22px;
    padding: 38px;
    color: #fff;
    margin: 8px 0 25px;
    box-shadow: 0 14px 32px rgba(30,52,112,.12);
}
.hero h1 { color: #fff !important; margin: 0 0 12px; line-height: 1.2; }
.hero p { color: #f1f5ff !important; margin: 0; font-size: 1rem; max-width: 820px; line-height: 1.7; }
.hero-pill {
    display: inline-block;
    border: 1px solid rgba(255,255,255,.48);
    color: #fff !important;
    border-radius: 999px;
    padding: 7px 13px;
    font-size: .75rem;
    font-weight: 700;
    letter-spacing: .04em;
    margin-bottom: 18px;
}

.section-title {
    color: #17243a !important;
    font-family: 'Manrope', sans-serif;
    font-size: 1.15rem;
    font-weight: 800;
    margin-bottom: 5px;
}
.section-help { color: #526176 !important; font-size: .92rem; line-height: 1.6; margin-bottom: 14px; }

.metric {
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 18px 20px;
    min-height: 90px;
    box-shadow: 0 3px 12px rgba(23,36,58,.035);
}
.metric-label { color: #526176 !important; font-size: .76rem; font-weight: 800; text-transform: uppercase; letter-spacing: .08em; }
.metric-value { color: #17243a !important; font-family: 'Manrope', sans-serif; font-size: 1.6rem; font-weight: 800; margin-top: 5px; }

.file-row {
    background: #fff;
    border: 1px solid #dce3ed;
    border-radius: 11px;
    padding: 13px;
    margin: 9px 0;
    color: #26364d !important;
    font-size: .92rem;
}
.empty-state {
    background: #fff;
    border: 1px dashed #b9c6d8;
    border-radius: 12px;
    padding: 22px;
    color: #46566d !important;
    font-size: .94rem;
    line-height: 1.75;
}
.empty-state strong { color: #17243a !important; }

[data-testid="stFileUploader"] {
    background: #fff !important;
    border: 1.5px dashed #aebdd1 !important;
    border-radius: 14px;
    padding: 14px;
}
[data-testid="stFileUploader"] *,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploader"] button {
    color: #26364d !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: #fff !important;
    border: 1px solid #d4deea !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background: #edf2ff !important;
    color: #2148bd !important;
    border: 1px solid #c8d5ff !important;
    font-weight: 700 !important;
}
[data-testid="stFileUploaderDropzone"] button:hover {
    background: #e1eaff !important;
    color: #173da9 !important;
}

.stButton > button[kind="primary"] {
    background: var(--blue) !important;
    color: #fff !important;
    border: 1px solid var(--blue) !important;
    border-radius: 10px;
    font-weight: 700;
    min-height: 46px;
    box-shadow: 0 5px 12px rgba(40,87,232,.18);
}
.stButton > button[kind="primary"]:hover {
    background: var(--blue-hover) !important;
    color: #fff !important;
    border-color: var(--blue-hover) !important;
}
.stButton > button[kind="primary"]:disabled {
    background: #aebde8 !important;
    color: #fff !important;
    border-color: #aebde8 !important;
    opacity: 1 !important;
    cursor: not-allowed;
}
.stButton > button:not([kind="primary"]) {
    background: #fff !important;
    color: #26364d !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px;
    font-weight: 650;
}
.stButton > button:not([kind="primary"]):hover {
    background: #f1f5ff !important;
    color: #173da9 !important;
    border-color: #9db2ed !important;
}

.stTextInput input, .stTextArea textarea,
.stSelectbox div[data-baseweb="select"] {
    border-radius: 10px;
    color: #17243a !important;
    background: #fff !important;
}
.stTextInput input::placeholder, .stTextArea textarea::placeholder {
    color: #718096 !important;
    opacity: 1 !important;
}
[data-testid="stExpander"] {
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 11px;
}
[data-testid="stAlert"] { color: #24344b !important; }
[data-testid="stAlert"] p { color: inherit !important; }
[data-testid="stCaptionContainer"] { color: #596a81 !important; }

/* High-contrast answer text and bullet points */
[data-testid="stMarkdownContainer"] ul,
[data-testid="stMarkdownContainer"] ol {
    color: #111827 !important;
    padding-left: 1.5rem !important;
}
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] li p {
    color: #111827 !important;
    opacity: 1 !important;
    line-height: 1.7 !important;
}
[data-testid="stMarkdownContainer"] li::marker {
    color: #000000 !important;
}
[data-testid="stMarkdownContainer"] strong,
[data-testid="stMarkdownContainer"] b {
    color: #000000 !important;
}

.footer { color: #65748a !important; font-size: .82rem; text-align: center; padding-top: 35px; }

@media (max-width: 700px) {
    .block-container { padding: 1rem 1rem 2rem; }
    .hero { padding: 25px 22px; border-radius: 16px; }
    .hero h1 { font-size: 1.8rem !important; }
}
</style>
""")


# =========================================================
# 4. SESSION STATE
# =========================================================

defaults = {
    "rag": None,
    "indexed_names": [],
    "indexed_chunks": 0,
    "last_answer": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 5. HERO
# =========================================================

render_html("""
<div class="hero">
    <span class="hero-pill">DOCUMENT INTELLIGENCE WORKSPACE</span>
    <h1>Make your documents<br>work smarter.</h1>
    <p>
        Bring your files together, find the information that matters,
        and get clear answers grounded in your own documents.
    </p>
</div>
""")


# =========================================================
# 6. DASHBOARD METRICS
# =========================================================

metric_a, metric_b = st.columns(2, gap="medium")

with metric_a:
    render_html(f"""
    <div class="metric">
        <div class="metric-label">Documents indexed</div>
        <div class="metric-value">{len(st.session_state.indexed_names)}</div>
    </div>
    """)

with metric_b:
    status = (
        "Ready to ask questions"
        if st.session_state.rag is not None
        else "Waiting for documents"
    )
    render_html(f"""
    <div class="metric">
        <div class="metric-label">Workspace status</div>
        <div class="metric-value" style="font-size:1.15rem">{html.escape(status)}</div>
    </div>
    """)

st.write("")


# =========================================================
# 7. UPLOAD AND DOCUMENT LIBRARY
# =========================================================

upload_col, library_col = st.columns([1.05, 0.95], gap="large")

with upload_col:
    render_html("""
    <div class="section-title">01. Add your documents</div>
    <div class="section-help">
        Upload PDF, Word or PowerPoint files to create your searchable knowledge base.
    </div>
    """)

    uploaded_files = st.file_uploader(
        "Choose documents",
        type=["pdf", "docx", "pptx"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Supported formats: PDF, DOCX and PPTX.",
    )

    if uploaded_files:
        st.caption(f"{len(uploaded_files)} file(s) selected")
        for file in uploaded_files:
            safe_name = html.escape(file.name)
            size_kb = file.size / 1024
            render_html(f"""
            <div class="file-row">
                📄 &nbsp; {safe_name}
                <span style="color:#718096"> · {size_kb:.0f} KB</span>
            </div>
            """)

    process = st.button(
        "Build knowledge base →",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    )

    if process:
        if not API_KEY:
            st.error(
                "API key is missing. Add GEMINI_API_KEY to your .env file "
                "and restart Streamlit."
            )
        elif not GENERATION_MODEL or not EMBEDDING_MODEL:
            st.error("Model configuration is incomplete. Check your .env file.")
        else:
            try:
                with st.spinner(
                    "Reading documents and building searchable index..."
                ):
                    docs = extract_documents(uploaded_files)

                    if not docs:
                        st.error(
                            "No readable text was found. Scanned PDFs may require OCR."
                        )
                    else:
                        rag = DocumentRAG(
                            api_key=API_KEY,
                            generation_model=GENERATION_MODEL,
                            embedding_model=EMBEDDING_MODEL,
                        )
                        rag.build_index(docs)

                        st.session_state.rag = rag
                        st.session_state.indexed_names = [
                            file.name for file in uploaded_files
                        ]
                        st.session_state.indexed_chunks = len(docs)
                        st.session_state.last_answer = None

                        st.success(
                            f"Knowledge base created successfully! "
                            f"Processed {len(docs)} document sections."
                        )
            except Exception as exc:
                st.error(f"Document processing failed: {exc}")


with library_col:
    render_html("""
    <div class="section-title">02. Your document library</div>
    <div class="section-help">
        Documents currently available to your document assistant.
    </div>
    """)

    if st.session_state.indexed_names:
        for name in st.session_state.indexed_names:
            safe_name = html.escape(name)
            render_html(f"""
            <div class="file-row">📘 &nbsp; {safe_name}</div>
            """)

        if st.button("Clear document library", use_container_width=True):
            st.session_state.rag = None
            st.session_state.indexed_names = []
            st.session_state.indexed_chunks = 0
            st.session_state.last_answer = None
            st.rerun()
    else:
        render_html("""
        <div class="empty-state">
            <strong>Your library is empty.</strong>
            <br><br>
            Upload one or more documents and build your knowledge base.
            Your indexed files will appear here.
        </div>
        """)


# =========================================================
# 8. AI DOCUMENT ASSISTANT
# =========================================================

st.write("")

render_html("""
<div class="section-title">03. Ask your documents</div>
<div class="section-help">
    Ask questions, summarize documents or generate practice questions using your uploaded files.
</div>
""")

if st.session_state.rag is None:
    st.info(
        "Build your knowledge base first. Your document assistant will become "
        "available after your documents are indexed."
    )
else:
    task_col, prompt_col = st.columns([0.34, 0.66], gap="medium")

    with task_col:
        mode = st.selectbox(
            "Choose an action",
            [
                "Question answering",
                "Summarize documents",
                "Create practice questions",
            ],
        )

    with prompt_col:
        if mode == "Question answering":
            prompt = st.text_input(
                "Your question",
                placeholder="What are the main findings and recommendations?",
            )
        elif mode == "Summarize documents":
            prompt = st.text_input(
                "Summary focus (optional)",
                placeholder="Focus on risks, findings and action items",
            )
        else:
            prompt = st.text_input(
                "Question focus (optional)",
                placeholder="Focus on chapters 2 and 3",
            )

    generate = st.button(
        "Generate insights",
        type="primary",
        disabled=(mode == "Question answering" and not prompt.strip()),
    )

    if generate:
        actual_prompt = prompt.strip()

        if mode == "Summarize documents" and not actual_prompt:
            actual_prompt = (
                "Summarize the uploaded documents. Organize the response "
                "into key topics and important takeaways."
            )
        elif mode == "Create practice questions" and not actual_prompt:
            actual_prompt = (
                "Create 5 multiple-choice practice questions from the uploaded "
                "documents. Include the correct answer and a brief explanation."
            )

        try:
            with st.spinner(
                "Finding relevant passages and preparing your response..."
            ):
                answer, sources = st.session_state.rag.answer(
                    actual_prompt,
                    mode=mode,
                )

            st.session_state.last_answer = {
                "answer": answer,
                "sources": sources,
            }
        except Exception as exc:
            st.error(f"Generation failed: {exc}")

    if st.session_state.last_answer:
        result = st.session_state.last_answer

        st.markdown("### Document insights")
        st.markdown(result["answer"])

        st.markdown("### Sources used")

        if result["sources"]:
            for i, source in enumerate(result["sources"], 1):
                source_name = source.get("source", "Document")
                source_location = source.get("location", "Unknown location")
                source_score = source.get("score", 0)
                source_text = source.get("text", "")

                with st.expander(
                    f"[{i}] {source_name} · {source_location} · "
                    f"Relevance {source_score:.2f}"
                ):
                    st.write(source_text)
        else:
            st.caption("No source passages were returned.")


# =========================================================
# 9. FOOTER
# =========================================================

render_html("""
<div class="footer">
    IntelliDocs AI · Clear answers from your own documents
</div>
""")
