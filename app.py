"""
IntellectPDF — Entry Point & State Router
"""

import streamlit as st

from core.llm_client import get_gemini_client, resolve_api_key
from ui.dashboard import render_dashboard
from ui.landing import render_landing_page, render_topbar
from ui.styles import get_app_css

st.set_page_config(
    page_title="IntellectPDF | Multi-Format Document Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_DEFAULTS = {
    "vector_store": None,
    "doc_stats": {},
    "analytics_data": None,
    "matrix_data": None,
    "quiz_data": None,
    "chat_history": [],
    "agent_outputs": {},
    "file_list": [],
    "corpus_sample": "",
    "uploader_version": 0,
    "cfg_chunk_size": 1000,
    "cfg_chunk_overlap": 200,
    "cfg_top_k": 4,
    "ui_theme": "Light",
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

st.markdown(get_app_css(st.session_state.ui_theme), unsafe_allow_html=True)

active_api_key = resolve_api_key()
if not active_api_key:
    render_topbar(show_reset=False)
    st.error(
        "Gemini API key not configured. Add `GOOGLE_API_KEY` or `GEMINI_API_KEY` in Streamlit Secrets (`.streamlit/secrets.toml`)."
    )
    st.stop()

gemini_client = get_gemini_client(active_api_key)

if st.session_state.vector_store is None:
    render_landing_page()
else:
    render_dashboard(gemini_client)

st.markdown(
    '<div class="ip-footer">Developed with ❤️ by <strong>Nishant Raj</strong> · IntellectPDF Platform · <a href="mailto:nishantraj6581@gmail.com">nishantraj6581@gmail.com</a></div>',
    unsafe_allow_html=True,
)
