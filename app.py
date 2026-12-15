"""Web chat.  streamlit run app.py"""
import uuid

import streamlit as st

from matching_agent import Session
from tools import fs_tools

st.set_page_config(page_title="Resume matcher", layout="wide")
st.title("Resume matcher")

if "session" not in st.session_state:
    st.session_state.session = Session(str(uuid.uuid4()))
    st.session_state.chat = []
session = st.session_state.session


def send(message: str, shown: str | None = None):
    st.session_state.chat.append(("user", shown or message))
    st.session_state.chat.append(("assistant", session.send(message)))


with st.sidebar:
    st.header("Job description")
    sample = fs_tools.read_file.invoke({"path": "job_description.txt"})
    jd = st.text_area("Paste or edit", sample, height=300)
    if st.button("Match candidates", type="primary") and jd.strip():
        st.session_state.session = session = Session(str(uuid.uuid4()))
        st.session_state.chat = []
        send(jd, "Match candidates against this job description.")
    values = session.state.values if session.started else {}
    if values.get("requirements"):
        st.header("Current requirements")
        st.json(values["requirements"])
    if values.get("report"):
        st.download_button("Download full report", values["report"], "match_report.md")

prompt = st.chat_input("e.g. Compare the top 3 matches side by side")
if prompt:
    send(prompt)
for role, text in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(text)
