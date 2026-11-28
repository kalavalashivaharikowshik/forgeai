"""Chat page: talk to a finished agent and see where every answer comes from."""

import streamlit as st
from api_client import ApiError
from components import badge, card, chips, esc, pick_examples

client = st.session_state["client"]


def show(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def artifact(name: str, file_name: str) -> dict:
    try:
        return client.artifact(name, file_name)
    except ApiError:
        return {}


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
if right.button("Clear chat"):
    chats[name] = []
history = chats.setdefault(name, [])


def render(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        tags = badge("declined: not in the documents", "warn") if message.get("refused") else ""
        for source in message.get("sources") or []:
            tags += badge(f"{source.get('document', '?')} · {source.get('location', '')}", "info")
        if tags:
            show(tags)
        if message.get("meta"):
            st.caption(message["meta"])


if not history:
    passport = artifact(name, "passport.json")
    topics = passport.get("must_answer_topics") or []
    refused = passport.get("must_refuse_topics") or []
    welcome = f"<b>Hi! I'm {esc(passport.get('agent_name', name))}.</b>"
    welcome += '<div class="fa-muted">I answer questions about:</div>' + chips(topics, "good")
    if refused:
        welcome += '<div class="fa-muted" style="margin-top:6px">I\'ll decline:</div>'
        welcome += chips(refused, "bad")
    welcome += (
        '<div class="fa-muted" style="margin-top:6px">Every answer comes from my documents, '
        "with its sources.</div>"
    )
    show(card(welcome))
    examples = pick_examples(artifact(name, "evals.json").get("cases", []))
    if examples:
        st.caption("Try a question from my own exam:")
        for number, example in enumerate(examples):
            if st.button(example, key=f"example-{name}-{number}"):
                st.session_state["pending_question"] = example
                st.rerun()

for message in history:
    render(message)

typed = st.chat_input("Ask the agent a question…")
question = typed or st.session_state.pop("pending_question", None)
if question:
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
