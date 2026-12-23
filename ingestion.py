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
import io
import json
import logging
import re
import shutil
import socket
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlparse

import docx            # python-docx: reads .docx files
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
# ---- Other formats and site crawling ----
SUPPORTED_EXTENSIONS = ["pdf", "docx", "doc", "txt", "md", "csv", "json", "png", "jpg", "jpeg"]
MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024
MAX_DOCX_UNZIPPED_BYTES = 50 * 1024 * 1024     # guards against zip bombs
MAX_DOCX_ENTRIES = 2000
MAX_JSON_DEPTH = 20
DOC_CONVERT_TIMEOUT_SECONDS = 60
MAX_SITE_PAGES = 6                             # the pasted page plus up to 5 linked pages
MIN_SITE_TEXT_CHARS = 200
ZIP_SIGNATURE = b"PK\x03\x04"                  # .docx files are zip archives
OLE_SIGNATURE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"   # old .doc files
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_SIGNATURE = b"\xff\xd8\xff"
SKIP_LINK_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".pdf",
    ".zip", ".mp4", ".mp3", ".css", ".js", ".ico",
)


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
# OTHER FILE TYPES
# ------------------------------------------------------------
def supported_formats_help():
    """Help text shown under the uploader."""
    return (
        "PDF, Word (.docx, .doc), text, Markdown, CSV, JSON, and images (PNG, JPG). "
        f"Up to {MAX_FILES_PER_UPLOAD} files, {MAX_PDF_SIZE_BYTES // (1024 * 1024)} MB each."
    )


def extract_file(uploaded_file, transcribe_image):
    """
    Send an uploaded file to the right reader, based on its extension and its
    file signature. `transcribe_image(data, mime_type)` is supplied by the app,
    so this module does not depend on the AI layer.
    """
    name = uploaded_file.name or ""
    extension = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    label = safe_name(name)

    if extension not in SUPPORTED_EXTENSIONS:
        raise IngestionError(f"Sorry, '{label}' is a file type I can't read yet.")
    if extension == "pdf":
        return extract_text_from_pdf(uploaded_file)

    data = uploaded_file.getvalue()
    if not data:
        raise IngestionError(f"'{label}' is empty.")

    is_image = extension in ("png", "jpg", "jpeg")
    size_limit = MAX_IMAGE_SIZE_BYTES if is_image else MAX_PDF_SIZE_BYTES
    if len(data) > size_limit:
        raise IngestionError(
            f"'{label}' is too large. Please keep it under {size_limit // (1024 * 1024)} MB."
        )

    if extension == "docx":
        return _extract_docx(label, data)
    if extension == "doc":
        return _extract_doc(label, data)
    if extension in ("txt", "md", "csv"):
        return _extract_text_file(label, data)
    if extension == "json":
        return _extract_json(label, data)
    return _extract_image(label, data, extension, transcribe_image)


def _extract_text_file(label, data):
    """Plain text, Markdown, and CSV: decoded as UTF-8."""
    if b"\x00" in data[:4096]:
        raise IngestionError(f"'{label}' looks like a binary file, not a text file.")
    try:
        text = clean_text(data.decode("utf-8-sig"))
    except UnicodeDecodeError as error:
        raise IngestionError(
            f"'{label}' isn't UTF-8 text. Please save it as UTF-8 and try again."
        ) from error
    if not text:
        raise IngestionError(f"'{label}' has no readable text.")
    return [ExtractedPage(text, None, label, "FILE", None)]


def _flatten_json(value, path, lines, depth=0):
    """Turn nested JSON into readable 'path: value' lines."""
    if depth > MAX_JSON_DEPTH:
        lines.append(f"{path}: (nested too deeply to show)")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            _flatten_json(item, child, lines, depth + 1)
    elif isinstance(value, list):
        for index, item in enumerate(value, start=1):
            _flatten_json(item, f"{path}[{index}]", lines, depth + 1)
    else:
        lines.append(f"{path}: {value}")


def _extract_json(label, data):
    try:
        parsed = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise IngestionError(f"'{label}' isn't valid JSON.") from error

    lines = []
    _flatten_json(parsed, "", lines)
    text = clean_text("\n".join(lines))
    if not text:
        raise IngestionError(f"'{label}' has no readable content.")
    return [ExtractedPage(text, None, label, "FILE", None)]


def _extract_docx(label, data):
    """Word .docx: check the zip archive first, then read paragraphs and tables."""
    if not data.startswith(ZIP_SIGNATURE):
        raise IngestionError(f"'{label}' isn't a valid Word document.")

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            total_unzipped = sum(info.file_size for info in infos)
            if len(infos) > MAX_DOCX_ENTRIES or total_unzipped > MAX_DOCX_UNZIPPED_BYTES:
                raise IngestionError(f"'{label}' is too complex to read safely.")
            names = archive.namelist()
    except zipfile.BadZipFile as error:
        raise IngestionError(f"'{label}' isn't a valid Word document.") from error

    if "word/document.xml" not in names:
        raise IngestionError(f"'{label}' isn't a valid Word document.")

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as error:
        raise IngestionError(
            f"'{label}' could not be opened. It may be corrupted or password-protected."
        ) from error

    lines = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))

    text = clean_text("\n".join(lines))
    if not text:
        raise IngestionError(f"No readable text was found in '{label}'.")
    return [ExtractedPage(text, None, label, "FILE", None)]


def _extract_doc(label, data):
    """Old Word .doc files: converted to .docx with LibreOffice, if it is installed."""
    if not data.startswith(OLE_SIGNATURE):
        raise IngestionError(f"'{label}' isn't a valid .doc file.")

    office = shutil.which("soffice") or shutil.which("libreoffice")
    if not office:
        raise IngestionError(
            f"Old .doc files need LibreOffice on this computer. "
            f"Please save '{label}' as .docx and try again."
        )

    with tempfile.TemporaryDirectory(prefix="drag_doc_") as workdir:
        source = Path(workdir) / "input.doc"
        source.write_bytes(data)
        try:
            # A list of arguments, never a shell string, so file names cannot inject commands.
            subprocess.run(
                [office, "--headless", "--norestore", "--convert-to", "docx",
                 "--outdir", workdir, str(source)],
                check=True,
                capture_output=True,
                timeout=DOC_CONVERT_TIMEOUT_SECONDS,
            )
        except (subprocess.SubprocessError, OSError) as error:
            logger.warning("LibreOffice could not convert %s", label)
            raise IngestionError(
                f"I couldn't convert '{label}'. Please save it as .docx and try again."
            ) from error

        converted = Path(workdir) / "input.docx"
        if not converted.exists():
            raise IngestionError(f"I couldn't convert '{label}'. Please save it as .docx.")
        return _extract_docx(label, converted.read_bytes())


def _extract_image(label, data, extension, transcribe_image):
    """PNG and JPG: the AI reads the text and describes diagrams, charts, and photos."""
    signature = PNG_SIGNATURE if extension == "png" else JPEG_SIGNATURE
    if not data.startswith(signature):
        raise IngestionError(f"'{label}' isn't a valid image file.")

    mime_type = "image/png" if extension == "png" else "image/jpeg"
    text = clean_text(transcribe_image(data, mime_type))
    if not text:
        raise IngestionError(f"I couldn't find any text or content to read in '{label}'.")
    return [ExtractedPage(text, None, label, "IMAGE", None)]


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


def _parse_html(final_url, html_bytes):
    """Pull the readable text and title out of one web page."""
    soup = BeautifulSoup(html_bytes, "html.parser")

    # Remove elements that carry no content for a reader.
    # The header is kept, because many portfolios put the owner's name there.
    for tag in soup(["script", "style", "noscript", "svg", "form",
                     "iframe", "template", "object", "embed", "nav", "footer"]):
        tag.decompose()

    # Read the whole page body, not just the first <article>.
    # One text item per line keeps each project card separate.
    body = soup.body or soup
    text = clean_text(body.get_text(separator="\n", strip=True))

    title_tag = soup.find("title")
    title = clean_text(title_tag.get_text(strip=True))[:120] if title_tag else ""
    title = title or urlparse(final_url).hostname or "web page"

    return ExtractedPage(text, None, title, "WEB", final_url), soup


def extract_text_from_site(url, max_pages=MAX_SITE_PAGES):
    """
    Read the pasted page, then follow links to other pages of the same website,
    up to max_pages in total. Pages that fail are skipped. The first page must work.
    """
    start_url = validate_url(url)
    start_host = urlparse(start_url).hostname.lower()

    queue = [start_url]
    seen = set()
    pages = []

    while queue and len(pages) < max_pages:
        current = queue.pop(0)
        marker = current.rstrip("/")
        if marker in seen:
            continue
        seen.add(marker)

        try:
            final_url, html_bytes = fetch_page(current)
        except IngestionError as error:
            if not pages:
                raise                      # the main page must work
            logger.info("Skipped %s: %s", current, error)
            continue

        page, soup = _parse_html(final_url, html_bytes)
        if page.text:
            pages.append(page)

        # Queue links that stay on the same website.
        for anchor in soup.find_all("a", href=True):
            link = urljoin(final_url, anchor["href"]).split("#")[0]
            parsed = urlparse(link)
            if parsed.scheme not in ("http", "https"):
                continue
            if (parsed.hostname or "").lower() != start_host:
                continue
            if parsed.path.lower().endswith(SKIP_LINK_EXTENSIONS):
                continue
            if link.rstrip("/") not in seen:
                queue.append(link)

    total_chars = sum(len(p.text) for p in pages)
    if total_chars < MIN_SITE_TEXT_CHARS:
        raise IngestionError(
            "This site builds its content with JavaScript, so I can only see an empty page. "
            "Try a page that shows its text directly, or save the page as a PDF and upload it."
        )
    return pages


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