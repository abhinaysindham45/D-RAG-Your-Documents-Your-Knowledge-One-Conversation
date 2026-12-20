"""
chat_bot.py
===========
The floating D-RAG chat window (bottom-right corner, as in the UI design).

This file only handles the chat UI. The answering logic is passed in as
`answer_question`, so the guardrails in rag_engine.py always run.

Layout fix: the window is 540px tall and the message area is 260px. The text
bar sits below the messages and always fits inside the window, so it is
never cut off. The window background is solid, so it is never transparent.

Safety handled here:
  * questions are length-limited in the input box,
  * a rate limit stops spam and runaway API costs,
  * all errors become friendly chat messages (never stack traces),
  * source names and links are escaped and checked before display.
"""

import logging

import streamlit as st

import safety_guardrails as guard
from rag_engine import RagError

logger = logging.getLogger("drag.chat")

# Heights in pixels. The window must be tall enough for header + messages + text bar.
CHAT_WINDOW_HEIGHT = 540
CHAT_MESSAGE_HEIGHT = 260


# ============================================================
# CHATBOT STYLING
# ============================================================
def inject_chatbot_css():
    """Positions the chat window and button, and gives the window a solid background."""
    st.markdown(
        f"""
        <style>
        /* Floating chat window: solid dark background, never transparent. */
        div.st-key-floating_chat {{
            position: fixed !important;
            right: 24px !important;
            bottom: 90px !important;
            width: 380px !important;
            max-width: calc(100vw - 32px) !important;
            height: {CHAT_WINDOW_HEIGHT}px !important;
            max-height: calc(100vh - 130px) !important;
            z-index: 999990 !important;
            background-color: #1e2130 !important;
            opacity: 1 !important;
            border: 1px solid #3d4259 !important;
            border-radius: 16px !important;
            box-shadow: 0 8px 35px rgba(0, 0, 0, 0.45) !important;
            padding: 16px !important;
            overflow: hidden !important;
        }}

        /* Text colour inside the window stays readable. */
        div.st-key-floating_chat,
        div.st-key-floating_chat * {{
            color: #fafafa;
        }}

        /* Floating toggle button (bottom-right). */
        div.st-key-chat_toggle {{
            position: fixed !important;
            right: 24px !important;
            bottom: 20px !important;
            width: 58px !important;
            height: 58px !important;
            z-index: 999999 !important;
        }}

        div.st-key-chat_toggle button {{
            width: 58px !important;
            height: 58px !important;
            border-radius: 50% !important;
            font-size: 25px !important;
            padding: 0 !important;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        }}

        /* Header text. */
        .drag-chat-heading {{
            font-size: 21px;
            font-weight: 700;
            margin-bottom: 2px;
        }}

        .drag-chat-subheading {{
            font-size: 12px;
            opacity: 0.7;
            margin-bottom: 6px;
        }}

        /* Scrollable message area with a fixed height. */
        div.st-key-chat_messages {{
            height: {CHAT_MESSAGE_HEIGHT}px !important;
            overflow-y: auto !important;
            border-radius: 8px;
        }}

        div.st-key-chat_messages [data-testid="stChatMessage"] {{
            padding: 8px 0;
            gap: 8px;
        }}

        /* Text bar: visible, with a clear background and border. */
        div.st-key-chat_form {{
            margin-top: 8px;
        }}

        div.st-key-chat_form [data-testid="stForm"] {{
            border: none !important;
            padding: 0 !important;
        }}

        div.st-key-chat_form input {{
            background-color: #2b2f42 !important;
            color: #fafafa !important;
            border: 1px solid #4a4f6a !important;
        }}

        /* Phones: the window takes most of the screen. */
        @media (max-width: 500px) {{
            div.st-key-floating_chat {{
                right: 10px !important;
                bottom: 82px !important;
                width: calc(100vw - 20px) !important;
                height: 75vh !important;
                max-height: calc(100vh - 100px) !important;
            }}

            div.st-key-chat_messages {{
                height: 40vh !important;
            }}

            div.st-key-chat_toggle {{
                right: 15px !important;
                bottom: 15px !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# ASKING ONE QUESTION (every failure becomes a chat message)
# ============================================================
def _ask(answer_question, question, document_id):
    """Run one question through the guarded pipeline and build the chat reply."""
    try:
        # Rate limit first, so spam cannot run up API costs.
        guard.enforce_rate_limit(st.session_state.chat_timestamps)

        with st.spinner("Searching your material..."):
            result = answer_question(question=question, document_id=document_id)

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
            "content": "I encountered an error while answering. Please try again.",
            "sources": [],
        }


# ============================================================
# FLOATING CHATBOT
# ============================================================
def render_chatbot(answer_question):
    """Draws the floating chat button and, when open, the chat window."""
    inject_chatbot_css()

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

    # --------------------------------------------------------
    # CLEAR THE CONVERSATION WHEN THE DOCUMENT CHANGES
    # (answers must never mix content from two documents)
    # --------------------------------------------------------
    if current_document_id != st.session_state.chat_document_id:
        st.session_state.messages = []
        st.session_state.chat_document_id = current_document_id

    # --------------------------------------------------------
    # FLOATING CHAT BUTTON
    # --------------------------------------------------------
    with st.container(key="chat_toggle"):
        if st.button(
            "✕" if st.session_state.chat_open else "💬",
            key="toggle_chat_button",
            help=(
                "Close D-RAG chat"
                if st.session_state.chat_open
                else "Open D-RAG chat"
            ),
        ):
            st.session_state.chat_open = not st.session_state.chat_open
            st.rerun()

    # Draw the window only when it is open.
    if not st.session_state.chat_open:
        return

    with st.container(key="floating_chat"):

        # ----------------------------------------------------
        # HEADER
        # ----------------------------------------------------
        st.markdown(
            """
            <div class="drag-chat-heading">💬 D-RAG Assistant</div>
            <div class="drag-chat-subheading">
                Ask questions about your document
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        # ----------------------------------------------------
        # SCROLLABLE MESSAGE HISTORY
        # ----------------------------------------------------
        with st.container(height=CHAT_MESSAGE_HEIGHT, key="chat_messages"):

            if not st.session_state.messages:
                if current_document_id:
                    st.markdown(
                        """
                        <div style="text-align:center; padding:30px 10px; opacity:0.75;">
                            <h4>How can I help?</h4>
                            <p>Ask me anything about your uploaded material.</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.info(
                        "Upload and analyze a document, or paste a link, "
                        "before starting a conversation."
                    )

            for message in st.session_state.messages:
                with st.chat_message(message["role"]):

                    if message["role"] == "user":
                        # The user's own text is shown literally, never as formatting.
                        st.markdown(guard.escape_markdown(message["content"]))
                    else:
                        st.markdown(message["content"])

                    # Sources appear only under assistant answers.
                    if message["role"] == "assistant" and message.get("sources"):
                        with st.expander("📚 Sources"):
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
                                    st.caption(f"{name} — Page {source['page']}")
                                elif link:
                                    st.markdown(f"[{name}]({link})")
                                else:
                                    st.caption(name)

        # ----------------------------------------------------
        # TEXT BAR AT THE BOTTOM OF THE WINDOW
        # ----------------------------------------------------
        with st.container(key="chat_form"):
            with st.form("drag_chat_form", clear_on_submit=True):

                question = st.text_input(
                    "Message",
                    placeholder=(
                        "Ask about your material..."
                        if current_document_id
                        else "Analyze a document to start chatting"
                    ),
                    label_visibility="collapsed",
                    disabled=not bool(current_document_id),
                    max_chars=guard.MAX_QUESTION_CHARS,   # input-side length guard
                )

                submitted = st.form_submit_button(
                    "Send ➤",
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
        # Clear the pending state first, so a rerun cannot ask it twice.
        st.session_state.chat_pending_question = None

        if not current_document_id:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": "Please analyze a document first.",
                    "sources": [],
                }
            )
            st.rerun()

        st.session_state.messages.append(
            {"role": "user", "content": pending_question, "sources": []}
        )

        reply = _ask(answer_question, pending_question, current_document_id)
        st.session_state.messages.append(reply)
        st.rerun()