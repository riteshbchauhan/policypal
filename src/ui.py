"""Streamlit chat interface for PolicyPal with citations and session management."""

from __future__ import annotations

import os
import time
import uuid
from typing import Any

import httpx
import streamlit as st

DEFAULT_API_URL = os.getenv("POLICYPAL_API_URL", "http://127.0.0.1:8000")

STARTER_QUESTIONS = [
    "How many earned leave days do I get per year?",
    "What is the hotel limit per night for an L3 employee travelling to Bengaluru?",
    "Can I paste customer data into a public AI chatbot?",
    "What is the per diem for an L5 employee on domestic travel?",
]


def _new_session_id() -> str:
    return f"chat-{uuid.uuid4().hex[:10]}"


def _init_state() -> None:
    if "api_url" not in st.session_state:
        st.session_state.api_url = DEFAULT_API_URL
    if "chats" not in st.session_state:
        first_id = _new_session_id()
        st.session_state.chats = {
            first_id: {
                "title": "New Chat",
                "messages": [],
            }
        }
        st.session_state.active_session_id = first_id
    elif st.session_state.get("active_session_id") not in st.session_state.chats:
        st.session_state.active_session_id = next(iter(st.session_state.chats))


def _create_new_chat() -> None:
    new_id = _new_session_id()
    st.session_state.chats[new_id] = {
        "title": "New Chat",
        "messages": [],
    }
    st.session_state.active_session_id = new_id


def _delete_chat(session_id: str, api_url: str) -> None:
    try:
        httpx.delete(f"{api_url.rstrip('/')}/sessions/{session_id}", timeout=5.0)
    except Exception:
        # Proceed with local UI cleanup even if the backend is currently offline.
        pass

    st.session_state.chats.pop(session_id, None)
    if not st.session_state.chats:
        _create_new_chat()
    elif st.session_state.active_session_id == session_id:
        st.session_state.active_session_id = next(iter(reversed(list(st.session_state.chats))))


def _check_backend_health(api_url: str) -> tuple[bool, dict[str, Any]]:
    try:
        resp = httpx.get(f"{api_url.rstrip('/')}/health", timeout=3.0)
        if resp.status_code == 200:
            return True, resp.json()
        return False, {"detail": f"HTTP {resp.status_code}"}
    except Exception as exc:
        return False, {"detail": str(exc)}


def _ask_backend(api_url: str, question: str, session_id: str) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    resp = httpx.post(
        f"{api_url.rstrip('/')}/ask",
        json={"question": question, "session_id": session_id},
        timeout=60.0,
    )
    latency_s = time.perf_counter() - t0
    resp.raise_for_status()
    return resp.json(), latency_s


def _render_citations(citations: list[dict[str, Any]], answerable: bool) -> None:
    if not answerable:
        st.caption("Status: Not covered in company policy documents")
        return

    if not citations:
        return

    with st.expander(f"Sources & Citations ({len(citations)})", expanded=True):
        for cit in citations:
            doc_id = cit.get("doc_id", "Unknown")
            section = cit.get("section")
            page = cit.get("page")
            snippet = cit.get("snippet")

            meta_bits = [f"**`{doc_id}`**"]
            if section:
                meta_bits.append(f"Section: {section}")
            if page is not None:
                meta_bits.append(f"Page {page}")
            st.markdown(" · ".join(meta_bits))
            if snippet:
                st.markdown(f"> {snippet}")


def _handle_user_query(prompt: str) -> None:
    session_id = st.session_state.active_session_id
    chat = st.session_state.chats[session_id]
    api_url = st.session_state.api_url

    if chat["title"] == "New Chat":
        clean_title = " ".join(prompt.split())
        chat["title"] = clean_title[:36] + ("..." if len(clean_title) > 36 else "")

    chat["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching Brightline policy documents..."):
            try:
                data, latency_s = _ask_backend(api_url, prompt, session_id)
                answer = data.get("answer", "")
                citations = data.get("citations", [])
                answerable = bool(data.get("answerable", False))

                st.markdown(answer)
                _render_citations(citations, answerable)
                st.caption(f"Answered in {latency_s:.2f}s · Session `{session_id}`")

                chat["messages"].append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "citations": citations,
                        "answerable": answerable,
                        "latency_s": latency_s,
                    }
                )
            except httpx.ConnectError:
                err_msg = (
                    f"Cannot reach PolicyPal API at `{api_url}`. "
                    "Start the backend first with `make run` or `uvicorn src.api:app --port 8000`."
                )
                st.error(err_msg)
            except httpx.HTTPStatusError as exc:
                st.error(f"API error ({exc.response.status_code}): {exc.response.text}")
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")


def main() -> None:
    st.set_page_config(
        page_title="PolicyPal — Brightline Policy Assistant",
        page_icon="📘",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _init_state()

    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 960px; }
        div[data-testid="stExpander"] details summary p { font-weight: 600; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.title("📘 PolicyPal")
        st.caption("Brightline Systems Policy Assistant")

        col_new, col_del = st.columns(2)
        with col_new:
            if st.button("＋ New Chat", use_container_width=True, type="primary"):
                _create_new_chat()
                st.rerun()
        with col_del:
            if st.button("🗑 Delete Chat", use_container_width=True):
                _delete_chat(st.session_state.active_session_id, st.session_state.api_url)
                st.rerun()

        st.divider()
        st.subheader("Conversations")
        active_id = st.session_state.active_session_id
        for sid in reversed(list(st.session_state.chats.keys())):
            chat_info = st.session_state.chats[sid]
            label = chat_info["title"]
            is_active = sid == active_id
            if st.button(
                f"{'▸ ' if is_active else ''}{label}",
                key=f"select_{sid}",
                use_container_width=True,
                type="secondary" if not is_active else "primary",
            ):
                st.session_state.active_session_id = sid
                st.rerun()

        st.divider()
        st.subheader("Session & Backend")
        st.text(f"Active ID: {active_id}")
        st.session_state.api_url = st.text_input(
            "API URL",
            value=st.session_state.api_url,
            help="FastAPI backend URL exposing /health, /ask, and /sessions.",
        )
        is_healthy, health_info = _check_backend_health(st.session_state.api_url)
        if is_healthy:
            chunks_loaded = health_info.get("chunks_loaded", "?")
            st.success(f"Backend Ready ({chunks_loaded} chunks)")
        else:
            st.warning("Backend Offline — run `make run`")

    active_id = st.session_state.active_session_id
    active_chat = st.session_state.chats[active_id]

    st.header("Brightline Policy Assistant")
    st.caption(
        "Ask questions about HR, IT, Travel, and Finance policies. "
        "Follow-up questions automatically remember your current chat session."
    )

    if not active_chat["messages"]:
        st.info("Start a conversation below or try one of these common employee questions:")
        cols = st.columns(2)
        for idx, sample in enumerate(STARTER_QUESTIONS):
            with cols[idx % 2]:
                if st.button(sample, key=f"starter_{idx}", use_container_width=True):
                    _handle_user_query(sample)
                    st.rerun()

    for msg in active_chat["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_citations(msg.get("citations", []), bool(msg.get("answerable", False)))
                latency = msg.get("latency_s")
                if latency is not None:
                    st.caption(f"Answered in {latency:.2f}s · Session `{active_id}`")

    if prompt := st.chat_input("Ask a question about Brightline policies..."):
        _handle_user_query(prompt)


if __name__ == "__main__":
    main()
