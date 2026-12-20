"""
Multi-Format Document Ingestion (PDF, Excel .xlsx/.xls, CSV) & FAISS Vector Indexing.
"""

import io
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


@st.cache_resource
def load_embedding_model() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def _extract_excel_or_csv_text(filename: str, raw_bytes: bytes) -> Tuple[List[Tuple[str, str]], int]:
    """Convert Excel sheets or CSV rows into clean readable text chunks per sheet."""
    pages_text: List[Tuple[str, str]] = []
    word_count = 0

    if filename.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw_bytes))
        text = _dataframe_to_text(df, sheet_name="CSV_Table")
        word_count += len(text.split())
        if text.strip():
            pages_text.append(("Sheet 1", text))
    else:
        excel = pd.ExcelFile(io.BytesIO(raw_bytes))
        for idx, sheet in enumerate(excel.sheet_names, start=1):
            df = excel.parse(sheet)
            text = _dataframe_to_text(df, sheet_name=sheet)
            word_count += len(text.split())
            if text.strip():
                pages_text.append((f"Sheet: {sheet} (#{idx})", text))

    return pages_text, word_count


def _dataframe_to_text(df: pd.DataFrame, sheet_name: str) -> str:
    if df.empty:
        return ""
    cols = ", ".join(str(c) for c in df.columns)
    lines = [f"Table [{sheet_name}] | Rows: {len(df)} | Columns: {cols}"]
    for idx, row in df.head(250).iterrows():
        row_pairs = [f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col])]
        if row_pairs:
            lines.append(f"Row {idx + 1}: " + " | ".join(row_pairs))
    return "\n".join(lines)


def process_uploaded_documents(
    uploaded_files: List[Any],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> Tuple[Optional[FAISS], Optional[Dict[str, Any]], str]:
    """Parse PDF, Excel, and CSV files into a unified FAISS vector store."""
    all_documents: List[str] = []
    all_metadatas: List[Dict[str, Any]] = []
    doc_catalog: Dict[str, Dict[str, Any]] = {}
    total_tokens = 0
    total_pages = 0
    sample_text_list: List[str] = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    for uploaded_file in uploaded_files:
        filename = uploaded_file.name
        lower = filename.lower()
        raw_bytes = uploaded_file.read()

        if lower.endswith((".xlsx", ".xls", ".csv")):
            try:
                sheet_items, file_words = _extract_excel_or_csv_text(filename, raw_bytes)
                file_pages = max(1, len(sheet_items))
                total_pages += file_pages
                for label, text in sheet_items:
                    if len(sample_text_list) < 15 and text.strip():
                        sample_text_list.append(f"[{filename} - {label}]: {text[:600]}")
                    for chunk in splitter.split_text(text):
                        all_documents.append(chunk)
                        all_metadatas.append({"source": filename, "page": label})
                total_tokens += file_words
                doc_catalog[filename] = {"pages": file_pages, "tokens": file_words, "type": "Spreadsheet"}
            except Exception as exc:
                st.warning(f"Skipped `{filename}`: could not parse spreadsheet ({exc}).")
            continue

        # PDF ingestion
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
        except Exception as exc:
            st.warning(f"Skipped `{filename}`: unreadable or corrupted PDF ({exc}).")
            continue

        file_pages = len(reader.pages)
        total_pages += file_pages
        file_words = 0

        for idx, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text() or ""
            except Exception:
                page_text = ""
            file_words += len(page_text.split())

            if len(sample_text_list) < 15 and page_text.strip():
                sample_text_list.append(f"[{filename} - Pg {idx + 1}]: {page_text[:550]}")

            for chunk in splitter.split_text(page_text):
                all_documents.append(chunk)
                all_metadatas.append({"source": filename, "page": idx + 1})

        if file_words == 0:
            st.warning(f"`{filename}` appears to be a scanned/image-only PDF with no extractable text.")

        total_tokens += file_words
        doc_catalog[filename] = {"pages": file_pages, "tokens": file_words, "type": "PDF"}

    if not all_documents:
        return None, None, ""

    embeddings = load_embedding_model()
    vector_store = FAISS.from_texts(texts=all_documents, embedding=embeddings, metadatas=all_metadatas)

    stats = {
        "doc_count": len(doc_catalog),
        "catalog": doc_catalog,
        "total_pages": total_pages,
        "total_tokens": total_tokens,
        "total_chunks": len(all_documents),
    }
    corpus_sample = "\n\n".join(sample_text_list)[:15000]
    return vector_store, stats, corpus_sample
