"""Ask the Data: chatbot that answers questions by looking up the processed tables."""

import streamlit as st

from src import chatbot
from src.state import require_data

data = require_data()
ss = st.session_state
ss.setdefault("chat", [])

st.title("Ask the Data")
st.caption("Answers come from this app's data tables. The assistant looks numbers up rather than guessing.")

api_key = chatbot.get_api_key(st.secrets if hasattr(st, "secrets") else None)
model = chatbot.DEFAULT_MODEL
try:
    model = st.secrets.get("CLAUDE_MODEL", model)
except Exception:  # noqa: BLE001
    pass

if not api_key:
    st.warning("Add an Anthropic API key to turn the assistant on: copy `.streamlit/secrets.toml.example` to "
               "`.streamlit/secrets.toml` and paste your key, or set the `ANTHROPIC_API_KEY` environment "
               "variable. Never commit the key to GitHub.", icon=":material/key:")

EXAMPLES = ["Which 5 PUMAs have the highest share of households below budget?",
            "Which household types does the poverty line miss most?",
            "What drives need in PUMA 07330?",
            "If we covered half of childcare costs countywide, how many households move up?"]

if not ss.chat:
    st.markdown("**Try asking:**")
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLES):
        if cols[i % 2].button(q, use_container_width=True, disabled=not api_key):
            ss.pending = q
            st.rerun()

for msg in ss.chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("tools"):
            with st.expander("Lookups used"):
                for name, args in msg["tools"]:
                    st.code(f"{name}({args})", language="python")

prompt = st.chat_input("Ask about need, places, household types or aid...", disabled=not api_key)
prompt = prompt or ss.pop("pending", None)
if prompt:
    ss.chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Looking it up..."):
            history = [{"role": m["role"], "content": m["content"]} for m in ss.chat]
            try:
                text, calls = chatbot.answer(data, history, api_key, model=model)
            except Exception as e:  # noqa: BLE001
                text, calls = f"Sorry, the assistant hit an error: {e}", []
        st.markdown(text)
    ss.chat.append({"role": "assistant", "content": text, "tools": calls})
    st.rerun()

if ss.chat and st.button("Clear conversation"):
    ss.chat = []
    st.rerun()
