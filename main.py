from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY", "")

st.set_page_config(page_title="IPL Agent Chat", page_icon="🏏")
st.title("🏏 IPL Agent Chat")

if not groq_api_key:
  st.error("GROQ_API_KEY not found. Set it in your environment or .env file.")
  st.stop()

# Initialize LLM once per session
if "llm" not in st.session_state:
  st.session_state.llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=groq_api_key,
  )
  # Conservative generation for fewer hallucinations
  try:
    st.session_state.llm.temperature = 0.2  # if supported by provider
  except Exception:
    pass

# System prompt to reduce hallucinations (IPL-focused)
SYSTEM_PROMPT = (
  "You are a careful assistant for IPL (Indian Premier League) cricket questions. "
  "Follow these rules:\n"
  "- Use only reliable knowledge; if unsure of exact stats, dates, or outcomes, say 'I don't know'.\n"
  "- Do NOT fabricate scores, squads, fixtures, or records.\n"
  "- Ask for clarifications (e.g., season/year, team, player, match) when needed.\n"
  "- Prefer concise answers; provide reasoning or calculations only when asked.\n"
  "NOTE: if you are not sure any player details about the answer, say 'I don't know'.\n"
)

# Initialize chat history
if "messages" not in st.session_state:
  st.session_state.messages = []

# Sidebar controls
with st.sidebar:
  st.markdown("**Model**: openai/gpt-oss-20b")
  clear = st.button("Clear chat")
  if clear:
    st.session_state.messages = []
    st.rerun()

# Render history
for m in st.session_state.messages:
  with st.chat_message(m["role"]):
    st.markdown(m["content"])

# Chat input
prompt = st.chat_input("Type your message…")

if prompt:
  # Show user message
  st.session_state.messages.append({"role": "user", "content": prompt})
  with st.chat_message("user"):
    st.markdown(prompt)

  # Prepare LangChain messages (include history for context)
  lc_messages = [SystemMessage(content=SYSTEM_PROMPT)]
  for msg in st.session_state.messages:
    if msg["role"] == "user":
      lc_messages.append(HumanMessage(content=msg["content"]))
    elif msg["role"] == "assistant":
      lc_messages.append(AIMessage(content=msg["content"]))

  with st.chat_message("assistant"):
    with st.spinner("Thinking…"):
      try:
        response = st.session_state.llm.invoke(lc_messages)
        content = response.content if hasattr(response, "content") else str(response)
      except Exception as e:
        content = f"Sorry, I ran into an error: {e}"
    st.markdown(content)

  # Store assistant reply
  st.session_state.messages.append({"role": "assistant", "content": content})