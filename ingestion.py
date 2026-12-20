"""
ingestion.py
============
Turns untrusted input (uploaded PDFs and web links) into clean text.

Everything that touches outside input lives here:
  * PDF checks    : extension, file signature, size, encryption, page count,
                    embedded JavaScript, and scanned (no text layer) detection.
  * URL checks    : scheme, credentials, ports, private/local addresses,
                    every redirect re-validated, size and content-type limits.
  * Extraction    : text from PDF pages or the main content of a web page,
                    control-character cleanup, and splitting into chunks.

All problems are raised as IngestionError. Its message is written to be
shown directly to the user, so it never contains stack traces or secrets.
"""

import ipaddress
import logging
import re
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

import pymupdf
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger("drag.ingestion")


# ------------------------------------------------------------
# LIMITS (tune these for your server and budget)
# ------------------------------------------------------------
MAX_FILES_PER_UPLOAD = 5
MAX_PDF_SIZE_BYTES = 20 * 1024 * 1024          # 20 MB per PDF
MAX_PDF_PAGES = 300
BLOCK_PDF_JAVASCRIPT = True                    # refuse PDFs that embed scripts
MAX_URL_LENGTH = 2048
MAX_WEB_SIZE_BYTES = 5 * 1024 * 1024           # 5 MB of HTML
MAX_REDIRECTS = 5
REQUEST_TIMEOUT_SECONDS = 15
MAX_TOTAL_TEXT_CHARS = 600_000                 # keeps summary cost reasonable
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
USER_AGENT = "D-RAG Educational Reader/1.0"

PDF_SIGNATURE = b"%PDF-"                       # every real PDF starts with this
ALLOWED_WEB_TYPES = {"text/html", "application/xhtml+xml", "text/plain"}
REDIRECT_CODES = {301, 302, 303, 307, 308}
ALLOWED_PORTS = {None, 80, 443}
JAVASCRIPT_PATTERN = re.compile(rb"/(?:JavaScript|JS)(?![A-Za-z])")
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class IngestionError(Exception):
    """A user-facing problem with an uploaded file or a web link."""


@dataclass
class ExtractedPage:
    """One unit of extracted text plus where it came from (for citations)."""
    text: str
    page_number: int | None
    source: str
    source_type: str          # "PDF" or "WEB"
    url: str | None


# ------------------------------------------------------------
# SHARED HELPERS
# ------------------------------------------------------------
def safe_name(name, max_length=80):
    """Keep only harmless characters so a file name displays safely."""
    cleaned = re.sub(r"[^\w .()-]", "_", str(name or "")).strip()
    return cleaned[:max_length] or "untitled"


def clean_text(text):
    """Remove control characters and collapse messy whitespace."""
    text = CONTROL_CHARS.sub(" ", text or "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def enforce_text_limit(pages):
    """Refuse material that would be too expensive to summarize."""
    total = sum(len(page.text) for page in pages)
    if total > MAX_TOTAL_TEXT_CHARS:
        raise IngestionError(
            f"The material is too large ({total:,} characters). "
            f"The limit is {MAX_TOTAL_TEXT_CHARS:,}. "
            "Please upload fewer or smaller files."
        )


# ------------------------------------------------------------
# PDF INTAKE
# ------------------------------------------------------------
def validate_pdf_bytes(file_name, data):
    """Check the file name, size, and signature before parsing anything."""
    label = safe_name(file_name)

    # 1. Extension check (cheap first line of defense).
    if not str(file_name).lower().endswith(".pdf"):
        raise IngestionError(f"'{label}' is not a .pdf file.")

    # 2. Empty and oversized files.
    if not data:
        raise IngestionError(f"'{label}' is empty.")
    if len(data) > MAX_PDF_SIZE_BYTES:
        size_mb = MAX_PDF_SIZE_BYTES // (1024 * 1024)
        raise IngestionError(f"'{label}' is larger than {size_mb} MB.")

    # 3. Magic bytes: a renamed .exe or .html file fails here.
    if not data.startswith(PDF_SIGNATURE):
        raise IngestionError(
            f"'{label}' is not a valid PDF (the PDF signature is missing)."
        )


def extract_text_from_pdf(uploaded_file):
    """Validate and extract text from one uploaded PDF. Returns ExtractedPages."""
    label = safe_name(uploaded_file.name)
    data = uploaded_file.getvalue()
    validate_pdf_bytes(uploaded_file.name, data)

    # 4. Embedded scripts: heuristic check on the raw bytes.
    #    We never run PDF scripts, but refusing them removes the risk entirely.
    if BLOCK_PDF_JAVASCRIPT and JAVASCRIPT_PATTERN.search(data):
        raise IngestionError(
            f"'{label}' contains embedded scripts, which are blocked for your safety."
        )

    # 5. Parse the PDF. Corrupted files raise here.
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as error:
        logger.warning("PyMuPDF could not open %s: %s", label, error)
        raise IngestionError(
            f"'{label}' could not be opened. The file may be corrupted."
        ) from error

    pages = []
    unreadable_pages = 0
    with document:
        # 6. Password-protected PDFs cannot be read without the password.
        if document.needs_pass:
            raise IngestionError(
                f"'{label}' is password-protected. Please upload an unlocked copy."
            )
        if document.page_count == 0:
            raise IngestionError(f"'{label}' has no pages.")
        if document.page_count > MAX_PDF_PAGES:
            raise IngestionError(
                f"'{label}' has {document.page_count} pages. "
                f"The limit is {MAX_PDF_PAGES}."
            )

        # 7. Read each page; one broken page should not kill the whole file.
        for number, page in enumerate(document, start=1):
            try:
                text = clean_text(page.get_text())
            except Exception:
                unreadable_pages += 1
                continue
            if text:
                pages.append(ExtractedPage(text, number, label, "PDF", None))

    if unreadable_pages:
        logger.warning("Skipped %d unreadable page(s) in %s", unreadable_pages, label)

    # 8. No text layer usually means a scanned image. OCR is not enabled here.
    if not pages:
        raise IngestionError(
            f"No selectable text was found in '{label}'. It may be a scanned "
            "image, which is not supported yet."
        )
    return pages


# ------------------------------------------------------------
# URL INTAKE
# ------------------------------------------------------------
def validate_url(raw_url):
    """Check the format of a link. Returns the cleaned URL or raises."""
    url = (raw_url or "").strip()

    if not url:
        raise IngestionError("Please paste a website link first.")
    if len(url) > MAX_URL_LENGTH:
        raise IngestionError("That link is too long.")
    if any(ch.isspace() for ch in url):
        raise IngestionError("Links cannot contain spaces.")

    parsed = urlparse(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise IngestionError("Only http:// and https:// links are supported.")
    if not parsed.hostname:
        raise IngestionError("That link does not look valid.")
    if parsed.username or parsed.password:
        raise IngestionError("Links containing login details are not allowed.")

    try:
        port = parsed.port
    except ValueError as error:
        raise IngestionError("That link has an invalid port number.") from error
    if port not in ALLOWED_PORTS:
        raise IngestionError("Only the standard web ports (80 and 443) are supported.")

    return url


def _ip_is_public(ip_text):
    """True only for globally routable addresses."""
    try:
        ip = ipaddress.ip_address(ip_text.split("%")[0])
    except ValueError:
        return False
    # Treat IPv4-mapped IPv6 (like ::ffff:127.0.0.1) as its IPv4 form.
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def assert_public_host(hostname):
    """
    Block SSRF: stop the app from being used to reach internal services
    (databases, cloud metadata at 169.254.169.254, your own router, etc.).
    We resolve the name and check every address it returns.
    Note: a DNS-rebinding attack in the split second between this check and
    the real request is a known limit; running the app inside a restricted
    network is the complete fix.
    """
    host = hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".lan")):
        raise IngestionError("Local network addresses are not allowed.")

    try:
        addresses = socket.getaddrinfo(host, None)
    except socket.gaierror as error:
        raise IngestionError("Could not find that website. Check the link.") from error

    for entry in addresses:
        if not _ip_is_public(entry[4][0]):
            logger.warning("Blocked a request to a non-public address")
            raise IngestionError(
                "That link points to a private network address, which is not allowed."
            )


def fetch_page(url):
    """
    Download a web page safely.
    * Redirects are followed manually so EVERY hop is re-validated.
    * Size is capped while streaming, so a huge page cannot fill memory.
    * Only text-like content types are accepted.
    Returns (final_url, raw_bytes).
    """
    current = validate_url(url)

    for hop in range(MAX_REDIRECTS + 1):
        assert_public_host(urlparse(current).hostname)

        try:
            response = requests.get(
                current,
                timeout=REQUEST_TIMEOUT_SECONDS,
                headers={"User-Agent": USER_AGENT},
                allow_redirects=False,   # we handle redirects ourselves
                stream=True,
            )
        except requests.Timeout as error:
            raise IngestionError("The website took too long to respond.") from error
        except requests.RequestException as error:
            raise IngestionError("Could not reach that website.") from error

        with response:
            if response.status_code in REDIRECT_CODES:
                location = response.headers.get("Location")
                if not location:
                    raise IngestionError("The website redirected without a destination.")
                # The new target goes through the full validation again.
                current = validate_url(urljoin(current, location))
                logger.info("Following redirect (hop %d)", hop + 1)
                continue

            if response.status_code >= 400:
                raise IngestionError(
                    f"The website returned an error (HTTP {response.status_code})."
                )

            media_type = (
                response.headers.get("Content-Type", "").split(";")[0].strip().lower()
            )
            if media_type not in ALLOWED_WEB_TYPES:
                raise IngestionError(
                    "That link is not a readable web page. "
                    "Files, images and videos are not supported."
                )

            declared = response.headers.get("Content-Length", "")
            if declared.isdigit() and int(declared) > MAX_WEB_SIZE_BYTES:
                raise IngestionError("The webpage is too large to process.")

            body = bytearray()
            try:
                for piece in response.iter_content(chunk_size=65536):
                    body.extend(piece)
                    if len(body) > MAX_WEB_SIZE_BYTES:
                        raise IngestionError("The webpage is too large to process.")
            except requests.RequestException as error:
                raise IngestionError("The connection to the website was interrupted.") from error

            return current, bytes(body)

    raise IngestionError("The link redirected too many times.")


def extract_text_from_url(url):
    """Fetch a web page and return its main text as a single ExtractedPage."""
    final_url, html_bytes = fetch_page(url)

    # BeautifulSoup detects the page encoding from the bytes itself.
    soup = BeautifulSoup(html_bytes, "html.parser")

    # Remove non-content elements (scripts, menus, ads' containers, forms).
    for tag in soup(
        [
            "script", "style", "nav", "footer", "header", "noscript",
            "svg", "form", "iframe", "template", "object", "embed",
        ]
    ):
        tag.decompose()

    # Prefer the article body when the page has one.
    main = soup.find("article") or soup.find("main") or soup.body or soup
    text = clean_text(main.get_text(separator=" ", strip=True))
    if not text:
        raise IngestionError("No readable text was found on this webpage.")

    title_tag = soup.find("title")
    title = clean_text(title_tag.get_text(strip=True))[:120] if title_tag else ""
    title = title or urlparse(final_url).hostname or "web page"

    return [ExtractedPage(text, None, title, "WEB", final_url)]


# ------------------------------------------------------------
# CHUNKING
# ------------------------------------------------------------
def create_chunks(pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Split pages into overlapping pieces so answers keep their context."""
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Invalid chunk settings (this is a developer error).")

    chunks = []
    for page in pages:
        text = page.text
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end]
            if piece.strip():
                chunks.append(
                    {
                        "text": piece,
                        "page_number": page.page_number,
                        "source": page.source,
                        "source_type": page.source_type,
                        "url": page.url,
                    }
                )
            if end == len(text):
                break
            start = end - chunk_overlap   # step back so chunks overlap
    return chunks