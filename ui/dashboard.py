"""
Modular Executive Dashboard for IntellectPDF:
  - Executive Analytics & Visual Insights
  - Cross-Document Comparison Matrix
  - Multi-Agent Specialist Synthesis
  - In-Built RAG ChatBot Studio (Quick Summary, Takeaways, Citations, Export)
  - Comprehension Quiz & Executive PDF Report Export
"""

import json
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from google.genai import types

from core.llm_client import clean_json_response, generate_content
from core.report_exporter import generate_pdf_report
from ui.landing import render_topbar


def render_dashboard(gemini_client: Any) -> None:
    render_topbar(show_reset=True)
    stats = st.session_state.doc_stats

    # Top KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="ip-kpi"><div class="ip-kpi-label">Indexed Files</div><div class="ip-kpi-val">{stats.get("doc_count", 0)}</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="ip-kpi"><div class="ip-kpi-label">Pages / Sheets</div><div class="ip-kpi-val">{stats.get("total_pages", 0)}</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="ip-kpi"><div class="ip-kpi-label">Extracted Words</div><div class="ip-kpi-val">{stats.get("total_tokens", 0):,}</div></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="ip-kpi"><div class="ip-kpi-label">Vector Chunks</div><div class="ip-kpi-val">{stats.get("total_chunks", 0)}</div></div>', unsafe_allow_html=True)

    st.markdown("")
    t_chat, t_analytics, t_compare, t_agents, t_quiz = st.tabs(
        ["💬 AI ChatBot", "📊 Executive Analytics", "⚖️ Cross-Document Matrix", "🤖 Specialist Agents", "📝 Quiz & PDF Report"]
    )

    with t_chat:
        _render_chatbot_tab(gemini_client)
    with t_analytics:
        _render_analytics_tab(gemini_client)
    with t_compare:
        _render_compare_tab(gemini_client)
    with t_agents:
        _render_agents_tab(gemini_client)
    with t_quiz:
        _render_quiz_and_export_tab(gemini_client)


def _run_chat_query(gemini_client: Any, user_query: str, top_k: int) -> None:
    now_str = datetime.now().strftime("%I:%M %p")
    st.session_state.chat_history.append({"role": "user", "content": user_query, "time": now_str})
    with st.chat_message("user"):
        st.markdown(user_query)
        st.caption(f"Sent at {now_str}")

    with st.chat_message("assistant"):
        with st.spinner("Searching indexed documents..."):
            retrieved = st.session_state.vector_store.similarity_search(user_query, k=top_k)
            context_str = ""
            sources_info = []
            for rdoc in retrieved:
                src_file = rdoc.metadata.get("source", "Unknown")
                page_num = rdoc.metadata.get("page", "Unknown")
                context_str += f"\n--- [{src_file} | {page_num}] ---\n{rdoc.page_content}\n"
                sources_info.append({
                    "source": src_file,
                    "page": page_num,
                    "text": rdoc.page_content[:260] + ("..." if len(rdoc.page_content) > 260 else ""),
                })

            history_tail = st.session_state.chat_history[-6:-1]
            conv_ctx = "\n".join(f"{m['role'].upper()}: {m['content'][:300]}" for m in history_tail)
            prompt = f"""You are IntellectPDF AI Assistant. Answer strictly using the retrieved document context below.
If information is missing, state that clearly. Include file names and page/sheet numbers inline.

Recent Conversation:
{conv_ctx}

Retrieved Context:
{context_str}"""

            try:
                resp = generate_content(
                    gemini_client,
                    contents=[prompt, f"User Query: {user_query}"],
                    config=types.GenerateContentConfig(temperature=0.15),
                )
                answer_text = resp.text or "No response generated."
                reply_time = datetime.now().strftime("%I:%M %p")
                st.markdown(answer_text)
                st.caption(f"IntellectPDF AI • {reply_time}")

                if sources_info:
                    with st.expander("📚 Source Attribution & Citations"):
                        for s in sources_info:
                            st.markdown(f"📄 **{s['source']}** | **Location:** `{s['page']}`")
                            st.caption(f"_{s['text']}_")
                with st.expander("📋 Copyable Markdown"):
                    st.code(answer_text, language="markdown")

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer_text,
                    "sources": sources_info,
                    "time": reply_time,
                })
            except Exception as exc:
                st.error(f"Chat Inference Error: {exc}")


def _render_chatbot_tab(gemini_client: Any) -> None:
    c1, c2, c3, c4, c5 = st.columns([1.6, 1.1, 1.1, 0.9, 1.1])
    with c1:
        top_k = st.slider("Retrieval Depth (Top-K)", 2, 10, st.session_state.cfg_top_k, key="dash_top_k")
        st.session_state.cfg_top_k = top_k
    with c2:
        q_sum = st.button("✨ Quick Summary", use_container_width=True)
    with c3:
        q_take = st.button("🎯 Key Takeaways", use_container_width=True)
    with c4:
        if st.button("🧹 Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    with c5:
        md_export = "\n\n---\n\n".join(
            f"### {m['role'].upper()} ({m.get('time', '')})\n{m['content']}"
            for m in st.session_state.chat_history
        ) or "# IntellectPDF Chat Export\nNo messages yet."
        st.download_button("📥 Export (.md)", data=md_export, file_name="intellectpdf_chat.md", mime="text/markdown", use_container_width=True)

    if not st.session_state.chat_history:
        st.caption("💡 Suggested starter questions:")
        s1, s2, s3 = st.columns(3)
        if s1.button("📌 Summarize key findings", use_container_width=True):
            _run_chat_query(gemini_client, "Provide a clear 5-bullet executive summary of the uploaded documents.", top_k)
        if s2.button("⚠️ Identify risks & gaps", use_container_width=True):
            _run_chat_query(gemini_client, "List the top risks, gaps, or action items mentioned across these files.", top_k)
        if s3.button("📊 Extract numbers & dates", use_container_width=True):
            _run_chat_query(gemini_client, "Extract the most important metrics, budgets, scores, or dates.", top_k)

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("time"):
                st.caption(f"{'You' if msg['role'] == 'user' else 'IntellectPDF AI'} • {msg['time']}")
            if msg.get("sources"):
                with st.expander("📚 Source Attribution & Citations"):
                    for s in msg["sources"]:
                        st.markdown(f"📄 **{s['source']}** | **Location:** `{s['page']}`")
                        st.caption(f"_{s['text']}_")
            if msg["role"] == "assistant":
                with st.expander("📋 Copyable Markdown"):
                    st.code(msg["content"], language="markdown")

    if q_sum:
        _run_chat_query(gemini_client, "Give me a structured executive summary of all uploaded files.", top_k)
    elif q_take:
        _run_chat_query(gemini_client, "Extract the top 5 actionable takeaways with exact page or sheet citations.", top_k)

    if prompt := st.chat_input("Ask anything across your uploaded PDFs, Excel sheets, or CSVs..."):
        _run_chat_query(gemini_client, prompt, top_k)


def _render_analytics_tab(gemini_client: Any) -> None:
    if st.button("🚀 Run Executive Analytics Engine", type="primary"):
        with st.spinner("Extracting quantitative KPIs & structured insights..."):
            prompt = """Analyze the document corpus and return ONLY valid JSON:
{
  "summary": "2-3 sentence executive summary.",
  "kpis": [{"label": "Metric Name", "value": "Value"}],
  "chart_data": [{"category": "Topic/Metric", "score": 85}],
  "risks": ["Key risk or finding 1", "Key risk or finding 2"]
}"""
            try:
                resp = generate_content(
                    gemini_client,
                    contents=[prompt, f"Corpus:\n{st.session_state.corpus_sample}"],
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2),
                )
                st.session_state.analytics_data = json.loads(clean_json_response(resp.text))
            except Exception as exc:
                st.error(f"Analytics Error: {exc}")

    data = st.session_state.analytics_data
    if not data:
        st.info("Click **Run Executive Analytics Engine** to extract KPIs, charts, and risk highlights.")
        return

    st.markdown(f'<div class="ip-card"><h4>Executive Summary</h4><p>{data.get("summary", "")}</p></div>', unsafe_allow_html=True)

    kpis = data.get("kpis", [])[:4]
    if kpis:
        cols = st.columns(len(kpis))
        for c, item in zip(cols, kpis):
            c.markdown(f'<div class="ip-kpi"><div class="ip-kpi-label">{item.get("label")}</div><div class="ip-kpi-val">{item.get("value")}</div></div>', unsafe_allow_html=True)

    chart_rows = data.get("chart_data", [])
    if chart_rows:
        fig = px.bar(pd.DataFrame(chart_rows), x="category", y="score", title="Document Topic & Strength Breakdown", color="score", color_continuous_scale="Blues")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=350, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    for r in data.get("risks", []):
        st.warning(f"⚠️ {r}")


def _render_compare_tab(gemini_client: Any) -> None:
    files = st.session_state.file_list
    if len(files) < 2:
        st.info("Upload at least 2 documents (PDF, Excel, or CSV) to run side-by-side comparison.")
        return

    chosen = st.multiselect("Select Documents to Compare", files, default=files[:2])
    if len(chosen) >= 2 and st.button("⚖️ Generate Comparative Matrix", type="primary"):
        with st.spinner("Comparing selected documents..."):
            snippets = []
            for fname in chosen:
                docs = st.session_state.vector_store.similarity_search(f"overview summary key points {fname}", k=4)
                snippets.append(f"=== {fname} ===\n" + "\n".join(d.page_content[:400] for d in docs))
            prompt = """Compare these documents side-by-side. Return clear Markdown with:
1. Comparison Table (Criteria vs Each Document)
2. Key Similarities
3. Key Discrepancies / Differences
4. Recommendation"""
            try:
                resp = generate_content(
                    gemini_client,
                    contents=[prompt, "\n\n".join(snippets)],
                    config=types.GenerateContentConfig(temperature=0.2),
                )
                st.session_state.matrix_data = resp.text
            except Exception as exc:
                st.error(f"Comparative Matrix Error: {exc}")

    if st.session_state.get("matrix_data"):
        st.markdown(st.session_state.matrix_data)


def _render_agents_tab(gemini_client: Any) -> None:
    col1, col2 = st.columns([2, 1])
    role = col1.selectbox(
        "Choose Specialist Agent",
        ["Financial & Risk Auditor", "Technical & Architecture Reviewer", "Legal & Compliance Analyst", "HR / Resume Evaluator"],
    )
    if col2.button("🤖 Run Specialist Analysis", type="primary", use_container_width=True):
        with st.spinner(f"Running {role}..."):
            prompt = f"Act as a {role}. Analyze the corpus below and output crisp structured findings, strengths, red flags, and 3 concrete recommendations."
            try:
                resp = generate_content(
                    gemini_client,
                    contents=[prompt, f"Corpus:\n{st.session_state.corpus_sample}"],
                    config=types.GenerateContentConfig(temperature=0.2),
                )
                st.session_state.agent_outputs[role] = resp.text
            except Exception as exc:
                st.error(f"Agent Error: {exc}")

    for agent_name, text in st.session_state.agent_outputs.items():
        with st.expander(f"🤖 {agent_name}", expanded=True):
            st.markdown(text)


def _render_quiz_and_export_tab(gemini_client: Any) -> None:
    c_left, c_right = st.columns([1.4, 1])
    with c_left:
        st.markdown("#### 📝 Comprehension Quiz")
        if st.button("Generate 5-Question Quiz", type="primary"):
            with st.spinner("Generating quiz from your documents..."):
                prompt = """Generate 5 multiple-choice questions from the corpus. Respond ONLY with a JSON array:
[{"id":1,"question":"...","options":["A","B","C","D"],"answer":"A","explanation":"..."}]"""
                try:
                    resp = generate_content(
                        gemini_client,
                        contents=[prompt, f"Corpus:\n{st.session_state.corpus_sample}"],
                        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.3),
                    )
                    st.session_state.quiz_data = json.loads(clean_json_response(resp.text))
                except Exception as exc:
                    st.error(f"Quiz Generation Error: {exc}")

        if st.session_state.quiz_data:
            with st.form("ip_quiz_form"):
                answers = {}
                for idx, q in enumerate(st.session_state.quiz_data):
                    st.markdown(f"**Q{idx + 1}. {q['question']}**")
                    answers[idx] = st.radio(f"Q{idx + 1}", q["options"], key=f"ip_q_{idx}", index=None, label_visibility="collapsed")
                if st.form_submit_button("Check Score"):
                    score = sum(1 for i, q in enumerate(st.session_state.quiz_data) if answers.get(i) == q["answer"])
                    st.success(f"Score: **{score} / {len(st.session_state.quiz_data)}**")
                    for i, q in enumerate(st.session_state.quiz_data):
                        st.caption(f"Q{i + 1} Correct: `{q['answer']}` — {q['explanation']}")

    with c_right:
        st.markdown("#### 📄 Executive PDF Report")
        doc_names = ", ".join(st.session_state.file_list[:3]) or "Uploaded Corpus"
        pdf_bytes = generate_pdf_report(
            doc_names,
            st.session_state.doc_stats,
            st.session_state.analytics_data or {},
            st.session_state.agent_outputs or {},
        )
        st.download_button(
            "📥 Download Executive Report (.pdf)",
            data=pdf_bytes,
            file_name="intellectpdf_executive_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
