"""Chat page: talk to a finished agent and see where every answer comes from."""

import streamlit as st
from api_client import ApiError

client = st.session_state["client"]

st.title("💬 Chat")
try:
    runs = client.runs()
except ApiError as exc:
    st.error(str(exc))
    st.stop()

ready = [run["name"] for run in runs if run.get("status") == "ok"]
if not ready:
    st.info("No finished agents yet. Build one on the Build page.")
    st.stop()

chats: dict[str, list[dict]] = st.session_state.setdefault("chats", {})
left, right = st.columns([4, 1])
chosen = st.session_state.get("selected_run")
name = left.selectbox("Agent", ready, index=ready.index(chosen) if chosen in ready else 0)
if right.button("Clear chat", use_container_width=False):
    chats[name] = []
headline = next((run.get("headline", "") for run in runs if run["name"] == name), "")
if headline:
    st.caption(headline)

history = chats.setdefault(name, [])


def render(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("refused"):
            st.caption("🛑 Declined: the documents don't support an answer")
        sources = message.get("sources") or []
        if sources:
            with st.expander(f"Sources ({len(sources)})"):
                for source in sources:
                    st.markdown(
                        f"- **{source.get('document', '?')}** · {source.get('location', '')} "
                        f"· `{source.get('chunk_id', '')}`"
                    )
        if message.get("meta"):
            st.caption(message["meta"])


for message in history:
    render(message)

if question := st.chat_input("Ask the agent a question…"):
    asked = {"role": "user", "content": question}
    history.append(asked)
    render(asked)
    with st.spinner("Thinking…"):
        try:
            reply = client.chat(name, question)
            content = reply.get("answer") or "_(empty answer)_"
            if reply.get("error"):
                content += f"\n\n⚠️ {reply['error']}"
            answer = {
                "role": "assistant",
                "content": content,
                "refused": reply.get("refused", False),
                "sources": reply.get("sources", []),
                "meta": f"{reply.get('tokens', 0)} tokens · {reply.get('latency_s', 0):.1f}s",
            }
        except ApiError as exc:
            answer = {"role": "assistant", "content": f"⚠️ {exc}"}
    history.append(answer)
    render(answer)
