"""
app.py
======
The D-RAG main page: the brand, the source input, the analysis pipeline,
the summary, and the chat window.

Pipeline:
  1. The user uploads PDFs or pastes a link.
  2. The input is validated and read safely      (ingestion.py)
  3. Hidden instructions are quarantined         (safety_guardrails.py)
  4. Text is chunked, embedded, and stored       (rag_engine.py + Qdrant)
  5. Gemini writes a summary                     (rag_engine.py)
  6. The chat window answers questions           (chat_bot.py)

Summary rule: the summary on screen always belongs to the input that is
currently selected. Switching from a PDF to a URL hides the PDF summary until
the URL is analyzed, and Analyze clears the old summary before it starts.

Run it with:  streamlit run app.py
"""

import html
import logging
import os
import uuid
from urllib.parse import urlparse

import streamlit as st
from dotenv import load_dotenv

import design
import ingestion
import rag_engine
import safety_guardrails as guard
from chat_bot import inject_chatbot_css, render_chatbot
from ingestion import IngestionError
from rag_engine import RagError


# ============================================================
# 1. SETUP
# ============================================================
load_dotenv()   # reads the .env file into environment variables

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("drag.app")

st.set_page_config(
    page_title="D-RAG",
    page_icon=design.robot_avatar_path(),   # the robot is the browser-tab icon
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Labels for the two input options.
SOURCE_FILE = "Upload file"
SOURCE_URL = "Paste URL"

# Session state defaults.
DEFAULTS = {
    "analysis": None,            # the result on screen: {"key", "document_id", "source_name", "summary"}
    "stored_document_id": None,  # newest document saved in Qdrant, kept for cleanup
    "document_id": None,         # id the chat uses; set on every run below
    "document_overview": "",     # summary text the chat uses for "what is this about?"
    "messages": [],              # chat history (used by chat_bot.py)
    "chat_timestamps": [],       # rate limiting (used by chat_bot.py)
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 2. STYLE
# ============================================================
# All colours, fonts, and layout rules live in design.py.
st.markdown(design.global_css(), unsafe_allow_html=True)
inject_chatbot_css()  # the chat window has its own CSS, injected after the global CSS


# ============================================================
# 3. STARTUP CHECKS
# ============================================================
try:
    rag_engine.ensure_collection()   # creates the vector collection if missing
except Exception:
    logger.exception("Vector database could not be opened")
    st.error(
        "The local storage couldn't be opened. Check that the app can write "
        "to the qdrant_data folder, then reload the page."
    )
    st.stop()


# ============================================================
# 4. HELPERS AND ANALYSIS PIPELINE
# ============================================================
def current_input_key(source_type, uploaded_files, url):
    """
    Identify what is selected right now. Two inputs with the same key contain
    the same material. Returns None when nothing usable is selected.
    """
    if source_type == SOURCE_FILE:
        if not uploaded_files:
            return None
        return ("PDF",) + tuple(
            (f.name, getattr(f, "size", None) or len(f.getvalue()))
            for f in uploaded_files
        )
    value = (url or "").strip()
    return ("URL", value) if value else None


def run_analysis(source_type, uploaded_files, url, status):
    """
    Run the full pipeline for the selected source.
    Raises IngestionError or RagError with messages that are safe to show.
    `status` is a Streamlit status box that tells the user what is happening.
    """
    input_key = current_input_key(source_type, uploaded_files, url)
    if input_key is None:
        raise IngestionError("Upload a PDF or paste a link first, then I can get reading.")

    # Fail fast if the API key is missing, before any heavy work.
    rag_engine.get_gemini_client()

    # ---- Step 1: read the source safely ----
    if source_type == SOURCE_FILE:
        if len(uploaded_files) > ingestion.MAX_FILES_PER_UPLOAD:
            raise IngestionError(
                f"That's a lot at once. Please upload up to {ingestion.MAX_FILES_PER_UPLOAD} PDFs."
            )

        pages = []
        for uploaded in uploaded_files:
            status.write(f"Opening {ingestion.safe_name(uploaded.name)}")
            pages.extend(ingestion.extract_file(uploaded, transcribe_image=rag_engine.transcribe_image))

        source_label = ", ".join(ingestion.safe_name(f.name) for f in uploaded_files)

    else:
        status.write("Visiting the site and its main page carefully")
        pages = ingestion.extract_text_from_site(url)
        page_count = len(pages)
        source_label = (
            f"{urlparse(url).hostname} ({page_count} page{'' if page_count == 1 else 's'})"
        )

    # ---- Step 2: size check and chunking ----
    ingestion.enforce_text_limit(pages)
    status.write("Cutting it into bite-size pieces")
    chunks = ingestion.create_chunks(pages)
    if not chunks:
        raise IngestionError("I couldn't find any readable text in that material.")

    # ---- Step 3: quarantine hidden instructions (indirect prompt injection) ----
    status.write("Checking for hidden instructions")
    safe_chunks, quarantined = guard.screen_chunks(chunks)
    if not safe_chunks:
        raise IngestionError(
            "Every part of this material was flagged for hidden instructions, "
            "so I can't safely read it."
        )

    # ---- Step 4: embeddings and storage ----
    status.write("Building a search index")
    embeddings = rag_engine.embed_texts([chunk["text"] for chunk in safe_chunks])

    document_id = str(uuid.uuid4())
    rag_engine.store_chunks(safe_chunks, embeddings, document_id)

    # ---- Step 5: summary (remove the new data if this step fails) ----
    status.write("Writing your summary")
    try:
        summary = rag_engine.generate_summary(safe_chunks)
    except Exception:
        rag_engine.delete_document(document_id)
        raise

    # ---- Step 6: remove the previously stored document now that the new one is ready ----
    previous_id = st.session_state.stored_document_id
    if previous_id:
        rag_engine.delete_document(previous_id)

    return {
        "key": input_key,
        "document_id": document_id,
        "source_name": source_label,
        "summary": summary,
        "quarantined": quarantined,
    }


# ============================================================
# 5. BRAND AND INPUT
# ============================================================
st.markdown(
    '<div class="brand-title">D<span>-</span>RAG</div>'
    '<div class="brand-tagline">Read it. Ask it. Understand it.</div>'
    '<p class="brand-lede">Drop in a file or paste a link. I\'ll read it, write you '
    "a summary, and answer your questions, but only about what you shared.</p>",
    unsafe_allow_html=True,
)

if not os.getenv("GEMINI_API_KEY"):
    st.warning("The Gemini key is missing from your .env file, so I can't read anything yet.")

# Source choice: Upload PDF / Paste URL.
source_type = st.radio(
    "Choose your source",
    [SOURCE_FILE, SOURCE_URL],
    horizontal=True,
    key="source_type",
    label_visibility="collapsed",
)

uploaded_files = None
url = ""

if source_type == SOURCE_FILE:
    uploaded_files = st.file_uploader(
        "Drop your files here",
        type=ingestion.SUPPORTED_EXTENSIONS,
        accept_multiple_files=True,
        key="pdf_upload",
        help=ingestion.supported_formats_help(),
    )
else:
    url = st.text_input(
        "Paste a link",
        placeholder="https://youe-site.com/...",
        key="web_url",
        max_chars=ingestion.MAX_URL_LENGTH,
    )

# The Analyze button is small and sits in its own container, so CSS can size it.
with st.container(key="analyze_wrap"):
    analyze_clicked = st.button("Analyze", type="primary")

# ---- Run the analysis when the button is clicked ----
if analyze_clicked:
    # Clear the old summary first, so it can never be mistaken for the new result.
    st.session_state.analysis = None

    try:
        with st.status("Reading it now...", expanded=True) as status:
            result = run_analysis(source_type, uploaded_files, url, status)
            status.update(label="All read", state="complete", expanded=False)

        st.session_state.analysis = {
            "key": result["key"],
            "document_id": result["document_id"],
            "source_name": result["source_name"],
            "summary": result["summary"],
        }
        st.session_state.stored_document_id = result["document_id"]
        st.session_state.messages = []      # new document, new conversation

        st.toast("Your summary is ready.")
        if result["quarantined"]:
            st.warning(
                f"I skipped {result['quarantined']} passage(s) that tried to give me hidden "
                "instructions. The rest of the material is fine."
            )

    except (IngestionError, RagError, guard.GuardrailViolation) as error:
        # Expected problems: show the message as is.
        st.error(str(error))
    except Exception:
        # Unexpected problems: log the details and show a calm message.
        logger.exception("Unexpected failure during analysis")
        st.error("Something unexpected happened while reading. Could you try again?")


# ============================================================
# 6. WHICH RESULT TO SHOW
# ============================================================
# Show a result only if it belongs to the input selected right now.
input_key = current_input_key(source_type, uploaded_files, url)
analysis = st.session_state.analysis
shown = (
    analysis
    if analysis is not None and input_key is not None and analysis["key"] == input_key
    else None
)

# The chat may only answer about the material on screen.
st.session_state.document_id = shown["document_id"] if shown else None
st.session_state.document_overview = shown["summary"] if shown else ""


# ============================================================
# 7. SUMMARY
# ============================================================
if shown:
    st.divider()
    st.markdown('<div class="section-title">Summary</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-meta">From {html.escape(shown["source_name"])}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(shown["summary"])
    st.divider()
    st.markdown(
        '<p class="caption-line">Tap the robot in the corner to ask anything else about this material.</p>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<footer class="caption-line">@2027 | Document-Retrieval Augumented Generation | Gemini API | </footer>',
        unsafe_allow_html=True
    )


# ============================================================
# 8. CHAT WINDOW
# ============================================================
render_chatbot(answer_question=rag_engine.answer_question)