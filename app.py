"""
app.py
======
The D-RAG main page: source input, guarded analysis pipeline, summary, chatbot.

Summary rule: the summary on screen always belongs to the input that is
currently selected. Switching from a PDF to a URL hides the PDF summary until
the URL is analyzed. Clicking Analyze clears the old summary before it starts.

Run it with:  streamlit run app.py
"""

import logging
import os
import uuid

import streamlit as st
from dotenv import load_dotenv

import ingestion
import rag_engine
import safety_guardrails as guard
from chat_bot import render_chatbot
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
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Labels for the two input options (matching the UI design).
SOURCE_PDF = "Upload PDF"
SOURCE_URL = "Paste URL"

# Session state defaults.
DEFAULTS = {
    "analysis": None,            # the result on screen: {"key", "document_id", "source_name", "summary"}
    "stored_document_id": None,  # newest document saved in Qdrant, kept for cleanup
    "document_id": None,         # id the chatbot uses; set on every run below
    "messages": [],              # chat history (used by chat_bot.py)
    "chat_timestamps": [],       # rate limiting (used by chat_bot.py)
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 2. PAGE STYLING
# ============================================================
st.markdown(
    """
    <style>
    /* Centered layout: the content uses half of the screen width. */
    .block-container {
        width: 50vw !important;
        max-width: 50vw !important;
        margin: 0 auto !important;
        padding: 35px 0 120px 0 !important;
    }

    /* Big title, 180px as in the design. */
    div.drag-title {
        font-size: 180px !important;
        font-weight: 800 !important;
        line-height: 1 !important;
        letter-spacing: -4px !important;
        text-align: center !important;
        margin: 0 0 20px 0 !important;
    }

    div.drag-description {
        font-size: 20px;
        text-align: center;
        margin-bottom: 30px;
    }

    /* Center the "Upload PDF / Paste URL" options. */
    div[data-testid="stRadio"] > div {
        justify-content: center;
    }

    /* Phones and small tablets: use most of the width and a smaller title. */
    @media (max-width: 900px) {
        .block-container {
            width: 92vw !important;
            max-width: 92vw !important;
            padding: 25px 0 120px 0 !important;
        }
        div.drag-title {
            font-size: 90px !important;
            letter-spacing: -2px !important;
        }
        div.drag-description {
            font-size: 16px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. STARTUP CHECKS
# ============================================================
try:
    rag_engine.ensure_collection()   # creates the vector collection if missing
except Exception:
    logger.exception("Vector database could not be opened")
    st.error(
        "The vector database could not be opened. Check that the app can write "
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
    if source_type == SOURCE_PDF:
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
    `status` is a Streamlit status box used to report progress.
    """
    input_key = current_input_key(source_type, uploaded_files, url)
    if input_key is None:
        raise IngestionError("Please upload a PDF or paste a link first.")

    # Fail fast if the API key is missing, before doing any heavy work.
    rag_engine.get_gemini_client()

    # ---- Step 1: read the source safely ----
    if source_type == SOURCE_PDF:
        if len(uploaded_files) > ingestion.MAX_FILES_PER_UPLOAD:
            raise IngestionError(
                f"You can upload up to {ingestion.MAX_FILES_PER_UPLOAD} PDFs at once."
            )

        pages = []
        for uploaded in uploaded_files:
            status.write(f"Reading {ingestion.safe_name(uploaded.name)}...")
            pages.extend(ingestion.extract_text_from_pdf(uploaded))

        source_label = ", ".join(ingestion.safe_name(f.name) for f in uploaded_files)

    else:
        status.write("Fetching the webpage safely...")
        pages = ingestion.extract_text_from_url(url)
        source_label = pages[0].source

    # ---- Step 2: size check and chunking ----
    ingestion.enforce_text_limit(pages)
    status.write("Splitting the text into chunks...")
    chunks = ingestion.create_chunks(pages)
    if not chunks:
        raise IngestionError("No readable text could be extracted from the material.")

    # ---- Step 3: quarantine hidden instructions (indirect prompt injection) ----
    status.write("Screening for hidden instructions...")
    safe_chunks, quarantined = guard.screen_chunks(chunks)
    if not safe_chunks:
        raise IngestionError(
            "Security screening blocked all readable text in this material, "
            "so it cannot be analyzed."
        )

    # ---- Step 4: embeddings and storage ----
    status.write("Creating embeddings...")
    embeddings = rag_engine.embed_texts([chunk["text"] for chunk in safe_chunks])

    document_id = str(uuid.uuid4())
    status.write("Storing vectors...")
    rag_engine.store_chunks(safe_chunks, embeddings, document_id)

    # ---- Step 5: summary (remove the new data if this step fails) ----
    status.write("Writing the summary...")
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
# 5. MAIN PAGE
# ============================================================
st.markdown(
    '<div class="drag-title">D-RAG</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="drag-description">
        Upload educational material or paste a link, understand it,
        and ask questions about its contents.
    </div>
    """,
    unsafe_allow_html=True,
)

if not os.getenv("GEMINI_API_KEY"):
    st.warning("GEMINI_API_KEY is missing. Add it to your .env file to use D-RAG.")

# Source selector: "Upload PDF" / "Paste URL".
source_type = st.radio(
    "Choose your source",
    [SOURCE_PDF, SOURCE_URL],
    horizontal=True,
    key="source_type",
    label_visibility="collapsed",
)

uploaded_files = None
url = ""

if source_type == SOURCE_PDF:
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_upload",
        help=(
            f"Up to {ingestion.MAX_FILES_PER_UPLOAD} files, "
            f"{ingestion.MAX_PDF_SIZE_BYTES // (1024 * 1024)} MB each. "
            "Password-protected, scanned, or script-containing PDFs are not supported."
        ),
    )
    for uploaded in uploaded_files or []:
        st.caption(f"Selected: {guard.escape_markdown(ingestion.safe_name(uploaded.name))}")
else:
    url = st.text_input(
        "Website / Wikipedia / Blog URL",
        placeholder="https://...",
        key="web_url",
        max_chars=ingestion.MAX_URL_LENGTH,
    )

analyze_clicked = st.button(
    "🚀 Analyze Document",
    type="primary",
    use_container_width=True,
)

# ---- Run the analysis when the button is clicked ----
if analyze_clicked:
    # Clear the old summary first, so it can never be mistaken for the new result.
    st.session_state.analysis = None

    try:
        with st.status("Analyzing your material...", expanded=True) as status:
            result = run_analysis(source_type, uploaded_files, url, status)
            status.update(label="Analysis complete", state="complete", expanded=False)

        st.session_state.analysis = {
            "key": result["key"],
            "document_id": result["document_id"],
            "source_name": result["source_name"],
            "summary": result["summary"],
        }
        st.session_state.stored_document_id = result["document_id"]
        st.session_state.messages = []      # new document, new conversation

        st.success("Document analyzed successfully!")
        if result["quarantined"]:
            st.warning(
                f"{result['quarantined']} passage(s) were excluded because they "
                "contained hidden instructions that could manipulate the assistant."
            )

    except (IngestionError, RagError, guard.GuardrailViolation) as error:
        # Expected problems: show the message as is.
        st.error(str(error))
    except Exception:
        # Unexpected problems: log the details, show a calm message.
        logger.exception("Unexpected failure during analysis")
        st.error("Something went wrong while analyzing. Please try again.")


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

# The chatbot may only answer about the material on screen.
st.session_state.document_id = shown["document_id"] if shown else None


# ============================================================
# 7. SUMMARY
# ============================================================
if shown:
    st.divider()
    st.subheader("Summary:")
    st.caption(f"Source: {guard.escape_markdown(shown['source_name'])}")
    st.markdown(shown["summary"])
    st.divider()
    st.caption("Click the 💬 button in the bottom-right corner to ask questions about this material.")


# ============================================================
# 8. FLOATING CHATBOT
# ============================================================
render_chatbot(answer_question=rag_engine.answer_question)