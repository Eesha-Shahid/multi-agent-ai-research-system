"""Injects the stylesheet. Read on every run so CSS edits show up on refresh."""

from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).with_name("styles.css")


def inject_styles() -> None:
    css = CSS_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
