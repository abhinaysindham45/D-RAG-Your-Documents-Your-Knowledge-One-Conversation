import streamlit as st


# ============================================================
# CHATBOT STYLING
# ============================================================

def inject_chatbot_css():
    st.markdown(
        """
        <style>
        /* Floating chat window */
        div.st-key-floating_chat {
            position: fixed !important;
            right: 24px !important;
            bottom: 90px !important;
            width: 380px !important;
            max-width: calc(100vw - 32px) !important;
            height: 500px !important;
            max-height: calc(100vh - 130px) !important;
            z-index: 999990 !important;
            background: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.35);
            border-radius: 16px;
            box-shadow: 0 8px 35px rgba(0, 0, 0, 0.3);
            padding: 16px !important;
            overflow: hidden !important;
        }


        /* Floating toggle button */
        div.st-key-chat_toggle {
            position: fixed !important;
            right: 24px !important;
            bottom: 20px !important;
            width: 58px !important;
            height: 58px !important;
            z-index: 999999 !important;
        }

        div.st-key-chat_toggle button {
            width: 58px !important;
            height: 58px !important;
            border-radius: 50% !important;
            font-size: 25px !important;
            padding: 0 !important;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        }


        /* Chat window heading */
        .drag-chat-heading {
            font-size: 21px;
            font-weight: 700;
            margin-bottom: 2px;
        }

        .drag-chat-subheading {
            font-size: 12px;
            opacity: 0.7;
            margin-bottom: 10px;
        }


        /* Message area */
        div.st-key-chat_messages {
            height: 315px !important;
            overflow-y: auto !important;
            border-radius: 8px;
        }


        /* Message spacing */
        div.st-key-chat_messages [data-testid="stChatMessage"] {
            padding: 8px 0;
            gap: 8px;
        }


        /* Chat input form */
        div.st-key-chat_form {
            margin-top: 8px;
        }


        /* Mobile window */
        @media (max-width: 500px) {
            div.st-key-floating_chat {
                right: 10px !important;
                bottom: 82px !important;
                width: calc(100vw - 20px) !important;
                height: 70vh !important;
                max-height: calc(100vh - 100px) !important;
            }

            div.st-key-chat_messages {
                height: 45vh !important;
            }

            div.st-key-chat_toggle {
                right: 15px !important;
                bottom: 15px !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# FLOATING CHATBOT
# ============================================================

def render_chatbot(answer_question):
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

    current_document_id = st.session_state.get(
        "document_id"
    )

    # --------------------------------------------------------
    # CLEAR CONVERSATION WHEN DOCUMENT CHANGES
    # --------------------------------------------------------

    if (
        current_document_id
        != st.session_state.chat_document_id
    ):

        st.session_state.messages = []

        st.session_state.chat_document_id = (
            current_document_id
        )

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

            st.session_state.chat_open = (
                not st.session_state.chat_open
            )

            st.rerun()

    # --------------------------------------------------------
    # SHOW CHAT WINDOW ONLY WHEN OPEN
    # --------------------------------------------------------

    if not st.session_state.chat_open:

        return

    with st.container(key="floating_chat"):

        # ----------------------------------------------------
        # HEADER
        # ----------------------------------------------------

        st.markdown(
            """
            <div class="drag-chat-heading">
                💬 D-RAG Assistant
            </div>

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

        with st.container(
            height=315,
            key="chat_messages",
        ):

            if not st.session_state.messages:

                if current_document_id:

                    st.markdown(
                        """
                        <div style="
                            text-align:center;
                            padding:35px 10px;
                            opacity:0.7;
                        ">
                            <h4>How can I help?</h4>
                            <p>
                                Ask me anything about
                                your uploaded material.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                else:

                    st.info(
                        "Upload and analyze a document "
                        "before starting a conversation."
                    )

            for message in st.session_state.messages:

                with st.chat_message(
                    message["role"]
                ):

                    st.markdown(
                        message["content"]
                    )

                    if (
                        message["role"] == "assistant"
                        and message.get("sources")
                    ):

                        with st.expander(
                            "📚 Sources"
                        ):

                            seen_sources = set()

                            for source in message["sources"]:

                                source_key = (
                                    source.get("source"),
                                    source.get("page"),
                                    source.get("url"),
                                )

                                if source_key in seen_sources:

                                    continue

                                seen_sources.add(
                                    source_key
                                )

                                if source.get("page"):

                                    st.caption(
                                        f"{source['source']} "
                                        f"— Page {source['page']}"
                                    )

                                elif source.get("url"):

                                    st.markdown(
                                        f"[{source['source']}]"
                                        f"({source['url']})"
                                    )

                                else:

                                    st.caption(
                                        source.get(
                                            "source",
                                            "Unknown source",
                                        )
                                    )

        # ----------------------------------------------------
        # FIXED INPUT AT BOTTOM OF CHAT WINDOW
        # ----------------------------------------------------

        with st.container(
            key="chat_form"
        ):

            with st.form(
                "drag_chat_form",
                clear_on_submit=True,
            ):

                question = st.text_input(
                    "Message",
                    placeholder="Ask about your material...",
                    label_visibility="collapsed",
                    disabled=not bool(current_document_id),
                )

                submitted = st.form_submit_button(
                    "Send ➤",
                    use_container_width=True,
                    disabled=not bool(current_document_id),
                )

                if submitted and question.strip():

                    st.session_state.chat_pending_question = (
                        question.strip()
                    )

                    st.rerun()

    # --------------------------------------------------------
    # PROCESS QUESTION OUTSIDE THE CHAT CONTAINER
    # --------------------------------------------------------

    pending_question = (
        st.session_state.chat_pending_question
    )

    if pending_question:

        # Clear pending state before processing to prevent
        # accidental duplicate execution on reruns.

        st.session_state.chat_pending_question = None

        if not current_document_id:

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": (
                        "Please analyze a document first."
                    ),
                    "sources": [],
                }
            )

            st.rerun()

        st.session_state.messages.append(
            {
                "role": "user",
                "content": pending_question,
            }
        )

        try:

            with st.spinner(
                "Searching your document..."
            ):

                result = answer_question(
                    question=pending_question,
                    document_id=current_document_id,
                )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                }
            )

        except Exception:

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": (
                        "I encountered an error while "
                        "answering your question. "
                        "Please try again."
                    ),
                    "sources": [],
                }
            )

        st.rerun()