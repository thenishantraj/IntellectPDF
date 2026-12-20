"""
Clean, Professional Landing Page & Direct Multi-Format Uploader for IntellectPDF.
"""

import streamlit as st

from core.document_processor import process_uploaded_documents


def render_topbar(show_reset: bool = False) -> None:
    col_brand, col_theme, col_reset = st.columns([3.5, 0.8, 1.1])
    with col_brand:
        st.markdown(
            """
            <div class="ip-topbar">
                <div class="ip-brand">
                    <div class="ip-logo">🧠</div>
                    <div>
                        <div class="ip-title">IntellectPDF</div>
                        <div class="ip-caption">Multi-Format Document Intelligence & Grounded RAG Platform</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_theme:
        is_dark = st.session_state.get("ui_theme", "Light") == "Dark"
        lbl = "☀️ Light" if is_dark else "🌙 Dark"
        if st.button(lbl, key="ip_theme_toggle", use_container_width=True):
            st.session_state.ui_theme = "Light" if is_dark else "Dark"
            st.rerun()
    if show_reset:
        with col_reset:
            if st.button("🔄 New Documents", key="ip_reset_btn", use_container_width=True):
                st.session_state.vector_store = None
                st.session_state.doc_stats = {}
                st.session_state.analytics_data = None
                st.session_state.matrix_data = None
                st.session_state.quiz_data = None
                st.session_state.chat_history = []
                st.session_state.agent_outputs = {}
                st.session_state.file_list = []
                st.session_state.corpus_sample = ""
                st.rerun()


def render_landing_page() -> None:
    render_topbar(show_reset=False)

    st.markdown(
        """
        <div class="ip-hero">
            <span class="ip-badge">✨ MULTI-FORMAT RAG • PDF + EXCEL + CSV</span>
            <h1>Turn Dense Documents Into Instant Answers & Executive Insights</h1>
            <p>
                Upload PDFs, Excel workbooks, or CSV tables in one step. IntellectPDF indexes every page and sheet with
                FAISS, extracts structured KPIs, compares documents side-by-side, and answers questions with exact citations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            '<div class="ip-card"><h4>📄 PDF & 📊 Excel Ready</h4><p>Ingests multi-page PDFs alongside `.xlsx`, `.xls`, and `.csv` spreadsheets cleanly.</p></div>',
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            '<div class="ip-card"><h4>💬 Grounded RAG ChatBot</h4><p>Conversational Q&A with starter prompts, quick summaries, Markdown export, and page citations.</p></div>',
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            '<div class="ip-card"><h4>⚖️ Compare & Audit</h4><p>Cross-document comparison matrix, specialist agent synthesis, MCQ quizzes, and PDF briefings.</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### 📤 Upload Documents to Begin")
    uploaded_files = st.file_uploader(
        "Drag & drop PDF, Excel (.xlsx/.xls), or CSV files",
        type=["pdf", "xlsx", "xls", "csv"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_version}",
    )

    with st.expander("⚙️ Optional RAG Chunking Settings"):
        c1, c2, c3 = st.columns(3)
        st.session_state.cfg_chunk_size = c1.slider("Chunk Size", 500, 2000, st.session_state.cfg_chunk_size, 100)
        st.session_state.cfg_chunk_overlap = c2.slider("Chunk Overlap", 50, 400, st.session_state.cfg_chunk_overlap, 25)
        st.session_state.cfg_top_k = c3.slider("Top-K Retrieval", 2, 10, st.session_state.cfg_top_k)

    if uploaded_files:
        if st.button("🚀 Analyze & Index Documents", type="primary", use_container_width=True):
            with st.spinner("Parsing documents and building FAISS semantic index..."):
                vs, stats, sample = process_uploaded_documents(
                    uploaded_files,
                    chunk_size=st.session_state.cfg_chunk_size,
                    chunk_overlap=st.session_state.cfg_chunk_overlap,
                )
                if vs is None:
                    st.error("No extractable text was found in the uploaded files.")
                else:
                    st.session_state.vector_store = vs
                    st.session_state.doc_stats = stats
                    st.session_state.file_list = list(stats["catalog"].keys())
                    st.session_state.corpus_sample = sample
                    st.rerun()
