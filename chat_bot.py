"""
chat_bot.py
===========
The floating chat window in the bottom-right corner.

This file only draws the chat. The answering logic is passed in as
`answer_question`, so the guardrails in rag_engine.py always run.

Design choices:
  * square corners and a solid panel, so the window never looks transparent,
  * the robot avatar (from design.py) replaces the emoji button and the bot's messages,
  * a text bar that always fits inside the window,
  * two suggestion chips, so a first-time user knows what to ask.
"""

import logging

import streamlit as st

import design
import safety_guardrails as guard
from rag_engine import RagError

logger = logging.getLogger("drag.chat")

# Pixel heights. The window must hold header + messages + text bar.
CHAT_WINDOW_HEIGHT = 560
CHAT_MESSAGE_HEIGHT = 280

# Quick questions shown on an empty chat.
SUGGESTIONS = ["What is this about?", "What are the key points?"]


# ============================================================
# CHAT STYLING
# ============================================================
CHAT_CSS = """
/* ---------- The window: square corners, solid panel ---------- */
div.st-key-floating_chat {
    position: fixed !important;
    right: 24px !important;
    bottom: 96px !important;
    width: 390px !important;
    max-width: calc(100vw - 32px) !important;
    height: __WINDOW_H__px !important;
    max-height: calc(100vh - 140px) !important;
    z-index: 999990 !important;
    background-color: __PANEL__ !important;
    opacity: 1 !important;
    border: 1px solid __LINE__ !important;
    border-top: 3px solid __CORAL__ !important;
    border-radius: 0 !important;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.55) !important;
    padding: 18px !important;
    overflow: hidden !important;
}
div.st-key-floating_chat * { border-radius: 0 !important; }
div.st-key-floating_chat,
div.st-key-floating_chat p,
div.st-key-floating_chat li,
div.st-key-floating_chat label { color: __CREAM__; }

/* ---------- Header ---------- */
div.st-key-chat_head [data-testid="stImage"] img { border: 1px solid __LINE__; }
.chat-head-title {
    font-family: __DISPLAY__;
    font-size: 28px;
    line-height: 1.1;
    color: __CREAM__;
}
.chat-head-sub { font-size: 13px; color: __MUTED__; margin-top: 2px; }

/* ---------- Greeting ---------- */
.chat-greeting { padding: 6px 2px 10px 2px; }
.chat-greeting .chat-greeting-title {
    font-family: __DISPLAY__;
    font-size: 26px;
    color: __CREAM__;
}
.chat-greeting p { color: __MUTED__; font-size: 0.98rem; margin: 2px 0 0 0; }

/* ---------- Messages ---------- */
div.st-key-chat_messages {
    height: __MSG_H__px !important;
    overflow-y: auto !important;
    padding: 4px 6px 4px 0;
}
div.st-key-chat_messages [data-testid="stChatMessage"] {
    background-color: __PANEL_2__;
    padding: 10px 12px;
    margin-bottom: 8px;
}
div.st-key-chat_messages [data-testid="stChatMessage"] p {
    font-size: 0.98rem;
    line-height: 1.55;
}

/* Suggestion chips */
div.st-key-chat_messages button {
    background: transparent !important;
    border: 1px solid __LINE__ !important;
    color: __CREAM__ !important;
    font-family: __DISPLAY__ !important;
    font-size: 1rem !important;
    width: 100%;
}
div.st-key-chat_messages button p { color: inherit !important; font-family: __DISPLAY__ !important; }
div.st-key-chat_messages button:hover { border-color: __CORAL__ !important; color: __CORAL__ !important; }

/* ---------- Text bar ---------- */
div.st-key-chat_form [data-testid="stForm"] { border: none !important; padding: 0 !important; }
div.st-key-chat_form input {
    background-color: __PANEL_2__ !important;
    color: __CREAM__ !important;
    border: 1px solid __LINE__ !important;
    font-family: __BODY__ !important;
}
div.st-key-chat_form input:focus { border-color: __CORAL__ !important; box-shadow: none !important; }
div.st-key-chat_form button {
    background-color: __CORAL__ !important;
    color: __INK__ !important;
    border: none !important;
    font-family: __DISPLAY__ !important;
    font-size: 1.1rem !important;
}
div.st-key-chat_form button p { color: inherit !important; }
div.st-key-chat_form button:disabled {
    background-color: __LINE__ !important;
    color: __MUTED__ !important;
}

/* ---------- Floating robot button (bottom-right) ---------- */
div.st-key-chat_toggle {
    position: fixed !important;
    right: 24px !important;
    bottom: 20px !important;
    width: 64px !important;
    height: 64px !important;
    z-index: 999999 !important;
}
div.st-key-chat_toggle button {
    width: 64px !important;
    height: 64px !important;
    min-height: 64px !important;
    padding: 0 !important;
    border: 2px solid __CORAL__ !important;
    border-radius: 0 !important;
    background-color: __INK__ !important;
    background-image: url("__ROBOT__") !important;
    background-size: cover !important;
    background-position: center !important;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.5) !important;
}
div.st-key-chat_toggle button * { display: none !important; }   /* hides the text label */
div.st-key-chat_toggle button:hover { transform: translateY(-2px); }

/* ---------- Phones ---------- */
@media (max-width: 500px) {
    div.st-key-floating_chat {
        right: 10px !important;
        bottom: 84px !important;
        width: calc(100vw - 20px) !important;
        height: 74vh !important;
        max-height: calc(100vh - 100px) !important;
    }
    div.st-key-chat_messages { height: 40vh !important; }
    div.st-key-chat_toggle { right: 15px !important; bottom: 15px !important; }
}
"""


def inject_chatbot_css():
    """Adds the chat styles. Values come from design.py, so one edit restyles everything."""
    css = design.css_tokens(
        CHAT_CSS,
        {
            "__WINDOW_H__": str(CHAT_WINDOW_HEIGHT),
            "__MSG_H__": str(CHAT_MESSAGE_HEIGHT),
            "__ROBOT__": design.robot_data_uri(),
        },
    )
    st.markdown("<style>" + css + "</style>", unsafe_allow_html=True)


# ============================================================
# ASKING ONE QUESTION (every failure becomes a friendly message)
# ============================================================
def _ask(answer_question, question, document_id, overview):
    """Run one question through the guarded pipeline and build the chat reply."""
    try:
        # Rate limit first, so spam cannot run up API costs.
        guard.enforce_rate_limit(st.session_state.chat_timestamps)

        with st.spinner("Looking through the document..."):
            result = answer_question(
                question=question,
                document_id=document_id,
                overview=overview,
            )

        return {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        }

    except guard.GuardrailViolation as error:
        # Expected: bad input, an injection attempt, or the rate limit.
        return {"role": "assistant", "content": str(error), "sources": []}

    except RagError as error:
        # Expected: the AI or database is unavailable. The message is user-safe.
        return {"role": "assistant", "content": str(error), "sources": []}

    except Exception:
        # Unexpected: log the details for the developer, show a calm message.
        logger.exception("Unexpected error while answering a question")
        return {
            "role": "assistant",
            "content": "Something unexpected happened while I was reading. Could you try again?",
            "sources": [],
        }


# ============================================================
# FLOATING CHAT
# ============================================================
def render_chatbot(answer_question):
    """Draws the floating robot button and, when open, the chat window."""

    # --------------------------------------------------------
    # SESSION STATE
    # --------------------------------------------------------
    if "chat_open" not in st.session_state:
        st.session_state.chat_open = False

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "chat_pending_question" not in st.session_state:
        st.session_state.chat_pending_question = None

    if "chat_document_id" not in st.session_state:
        st.session_state.chat_document_id = None

    if "chat_timestamps" not in st.session_state:
        st.session_state.chat_timestamps = []

    # Set by app.py: None unless the material on screen has been analyzed.
    current_document_id = st.session_state.get("document_id")
    overview = st.session_state.get("document_overview", "")

    # --------------------------------------------------------
    # CLEAR THE CONVERSATION WHEN THE DOCUMENT CHANGES
    # (answers must never mix content from two documents)
    # --------------------------------------------------------
    if current_document_id != st.session_state.chat_document_id:
        st.session_state.messages = []
        st.session_state.chat_document_id = current_document_id

    # --------------------------------------------------------
    # FLOATING ROBOT BUTTON
    # --------------------------------------------------------
    with st.container(key="chat_toggle"):
        if st.button(
            "Chat",
            key="toggle_chat_button",
            help="Close the chat" if st.session_state.chat_open else "Ask about this document",
        ):
            st.session_state.chat_open = not st.session_state.chat_open
            st.rerun()

    # Draw the window only when it is open.
    if not st.session_state.chat_open:
        return

    with st.container(key="floating_chat"):

        # ----------------------------------------------------
        # HEADER: robot image and a short, friendly title
        # ----------------------------------------------------
        with st.container(key="chat_head"):
            col_avatar, col_text = st.columns([1, 4])
            with col_avatar:
                st.image(design.robot_avatar_path(), width=52)
            with col_text:
                st.markdown(
                    '<div class="chat-head-title">Ask D-RAG</div>'
                    '<div class="chat-head-sub">Questions about this document only</div>',
                    unsafe_allow_html=True,
                )
        st.divider()

        # ----------------------------------------------------
        # MESSAGE HISTORY (scrolls)
        # ----------------------------------------------------
        with st.container(height=CHAT_MESSAGE_HEIGHT, key="chat_messages"):

            if not st.session_state.messages:
                if current_document_id:
                    st.markdown(
                        '<div class="chat-greeting">'
                        '<div class="chat-greeting-title">Hi there!</div>'
                        "<p>I've read the document. What would you like to know?</p>"
                        "</div>",
                        unsafe_allow_html=True,
                    )
                    columns = st.columns(len(SUGGESTIONS))
                    for index, label in enumerate(SUGGESTIONS):
                        with columns[index]:
                            if st.button(label, key=f"suggest_{index}", use_container_width=True):
                                st.session_state.chat_pending_question = label
                                st.rerun()
                else:
                    st.info("Analyze a document first, then I'll be happy to chat about it.")

            for message in st.session_state.messages:
                avatar = "user" if message["role"] == "user" else design.robot_avatar_path()
                with st.chat_message(message["role"], avatar=avatar):

                    if message["role"] == "user":
                        # The user's own text is shown literally, never as formatting.
                        st.markdown(guard.escape_markdown(message["content"]))
                    else:
                        st.markdown(message["content"])

                    # Sources appear only under the robot's answers.
                    if message["role"] == "assistant" and message.get("sources"):
                        with st.expander("Where this came from"):
                            seen_sources = set()

                            for source in message["sources"]:
                                name = guard.escape_markdown(
                                    str(source.get("source", "Unknown source"))
                                )
                                key = (
                                    source.get("source"),
                                    source.get("page"),
                                    source.get("url"),
                                )
                                if key in seen_sources:
                                    continue
                                seen_sources.add(key)

                                link = guard.safe_http_url(source.get("url"))
                                if source.get("page"):
                                    st.caption(f"{name}, page {source['page']}")
                                elif link:
                                    st.markdown(f"[{name}]({link})")
                                else:
                                    st.caption(name)

        # ----------------------------------------------------
        # TEXT BAR
        # ----------------------------------------------------
        with st.container(key="chat_form"):
            with st.form("drag_chat_form", clear_on_submit=True):

                question = st.text_input(
                    "Message",
                    placeholder=(
                        "Ask about this document..."
                        if current_document_id
                        else "Analyze a document to start"
                    ),
                    label_visibility="collapsed",
                    disabled=not bool(current_document_id),
                    max_chars=guard.MAX_QUESTION_CHARS,   # input-side length guard
                )

                submitted = st.form_submit_button(
                    "Send →",
                    use_container_width=True,
                    disabled=not bool(current_document_id),
                )

                if submitted and question.strip():
                    st.session_state.chat_pending_question = question.strip()
                    st.rerun()

    # --------------------------------------------------------
    # PROCESS THE QUESTION OUTSIDE THE CHAT CONTAINER
    # --------------------------------------------------------
    pending_question = st.session_state.chat_pending_question

    if pending_question:
        st.session_state.chat_pending_question = None

        if not current_document_id:
            st.session_state.messages.append({
                "role": "assistant",
                "content": "Analyze a document first, then I can help with questions.",
                "sources": [],
            })
            st.rerun()

        st.session_state.messages.append(
            {"role": "user", "content": pending_question, "sources": []}
        )

        reply = None
        try:
            reply = _ask(answer_question, pending_question, current_document_id, overview)
        finally:
            # This runs even when Streamlit interrupts the run, for example after
            # another click. Without it, the question stays in the chat with no answer.
            if reply is None:
                reply = {
                    "role": "assistant",
                    "content": "That got interrupted before I could answer. Could you ask again?",
                    "sources": [],
                }
            st.session_state.messages.append(reply)
        st.rerun()