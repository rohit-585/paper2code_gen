"""Streamlit interface for the Paper2Code Minor project."""

from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

from minor_pipeline import run_pipeline


st.set_page_config(page_title="Paper2Code Minor", page_icon="📄", layout="wide")
st.title("📄 Paper2Code: Research Paper to Code")
st.caption("Academic Minor-project demo inspired by the PaperCoder architecture.")

with st.sidebar:
    st.header("Generation settings")
    modes = ["gemini", "mock", "openai"]
    if not os.getenv("GEMINI_API_KEY"):
        modes = ["mock", "gemini", "openai"]
        st.warning("GEMINI_API_KEY not found in .env, so mock mode is selected by default.")
    mode = st.selectbox(
        "LLM mode",
        modes,
        help="Mock is free/offline. Gemini needs GEMINI_API_KEY, OpenAI needs OPENAI_API_KEY (in .env).",
    )
    st.info("The pipeline never executes generated code on the host.")

uploaded = st.file_uploader("Upload a research paper PDF", type=["pdf"])
start = st.button("🚀 Start Generation", type="primary", disabled=uploaded is None)

if start and uploaded:
    try:
        with st.spinner("Extracting paper and running Planning → Analysis → Coding → Validation..."):
            result = run_pipeline(uploaded.getvalue(), uploaded.name, mode=mode)
        st.session_state["result"] = result
        st.success(f"Generation completed in {result['duration_seconds']} seconds.")
    except Exception as exc:
        st.error(f"Generation failed: {exc}")

result = st.session_state.get("result")
if result:
    if result["mode"] == "mock":
        st.warning("MOCK MODE: outputs are demonstrative and are not real LLM-generated scientific code.")
    else:
        st.success(f"{result['mode'].upper()} MODE: results were generated through the configured provider.")

    tabs = st.tabs(["Paper", "Planning", "Analysis", "Generated files", "Validation", "Downloads"])
    with tabs[0]:
        st.subheader(result["paper"]["title"])
        st.write(result["paper"]["abstract"])
        st.json({"sections_found": list(result["paper"]["sections"])})
    with tabs[1]:
        st.json(result["plan"])
    with tabs[2]:
        st.json(result["analysis"])
    with tabs[3]:
        for name, content in result["files"].items():
            with st.expander(name):
                st.code(content, language="python" if name.endswith(".py") else "text")
    with tabs[4]:
        validation = result["validation"]
        st.metric("Syntax valid", "Yes" if validation["syntax_valid"] else "No")
        st.metric("Required files", "Yes" if validation["required_files_present"] else "No")
        st.json(validation)
    with tabs[5]:
        zip_path = Path(result["zip_path"])
        st.download_button(
            "⬇️ Download generated repository ZIP",
            data=zip_path.read_bytes(),
            file_name=zip_path.name,
            mime="application/zip",
        )
        st.download_button(
            "⬇️ Download validation report",
            data=json.dumps(result["validation"], indent=2),
            file_name="validation.json",
            mime="application/json",
        )
