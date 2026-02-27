"""
data_loader.py — File I/O and Validation for SmartTender
=========================================================
Responsibility: read uploaded or on-disk text files, validate them,
and return clean Python strings.  No AI logic lives here.

Separation of Concerns:
  - data_loader.py  → I/O, validation, encoding handling
  - utils.py        → NLP and AI computations
  - app.py          → Streamlit UI rendering only
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — centralised so they can be tuned without touching logic
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSION = ".txt"
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB safety cap per file
DEFAULT_ENCODING = "utf-8"
FALLBACK_ENCODING = "latin-1"          # Common for European documents


# ============================================================================
# SECTION 1: STREAMLIT UPLOAD BUFFER LOADERS
# ============================================================================

def load_uploaded_file(uploaded_file) -> Optional[str]:
    """
    Read a single Streamlit UploadedFile object and return its text content.

    Handles encoding gracefully: tries UTF-8 first, falls back to Latin-1
    to accommodate European public procurement documents that may use
    ISO-8859-1 encoding.

    Parameters
    ----------
    uploaded_file : streamlit.runtime.uploaded_file_manager.UploadedFile
        The file object returned by st.file_uploader().

    Returns
    -------
    Optional[str]
        Decoded text content, or None if reading/decoding fails.
    """
    if uploaded_file is None:
        return None

    # Safety check: reject files that exceed the size cap
    uploaded_file.seek(0, 2)          # seek to end
    file_size = uploaded_file.tell()
    uploaded_file.seek(0)             # rewind

    if file_size > MAX_FILE_SIZE_BYTES:
        logger.warning(
            "File '%s' exceeds maximum size (%d bytes). Skipping.",
            uploaded_file.name,
            MAX_FILE_SIZE_BYTES,
        )
        return None

    raw_bytes = uploaded_file.read()

    # Attempt primary encoding, then fall back
    for encoding in (DEFAULT_ENCODING, FALLBACK_ENCODING):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            logger.debug("Encoding '%s' failed for '%s', trying next.", encoding, uploaded_file.name)

    logger.error("Could not decode file '%s' with any supported encoding.", uploaded_file.name)
    return None


def load_multiple_uploaded_files(uploaded_files: List) -> Dict[str, str]:
    """
    Load a list of Streamlit UploadedFile objects into a name→content mapping.

    Only files with the supported extension are processed; others are
    logged and silently skipped so the user receives partial results
    rather than a hard failure.

    Parameters
    ----------
    uploaded_files : List[UploadedFile]
        Files returned by st.file_uploader(accept_multiple_files=True).

    Returns
    -------
    Dict[str, str]
        Mapping of {display_name: file_content}.
        The display name is the filename without extension.
    """
    results: Dict[str, str] = {}

    for uf in uploaded_files:
        filename = getattr(uf, "name", "unknown")

        # Validate extension
        if not filename.lower().endswith(SUPPORTED_EXTENSION):
            logger.warning("Unsupported file type skipped: '%s'", filename)
            continue

        content = load_uploaded_file(uf)
        if content is not None:
            # Use filename without extension as the candidate display name
            display_name = Path(filename).stem.replace("_", " ").title()
            results[display_name] = content
            logger.info("Loaded CV: '%s' (%d chars)", display_name, len(content))

    return results


# ============================================================================
# SECTION 2: ON-DISK SAMPLE DATA LOADERS
# ============================================================================

def load_file_from_disk(file_path: str) -> Optional[str]:
    """
    Read a plain-text file from the local filesystem.

    Used when loading the bundled sample_data/ files so the user can
    run a demo without needing to upload anything.

    Parameters
    ----------
    file_path : str
        Absolute or relative path to a .txt file.

    Returns
    -------
    Optional[str]
        File contents as a string, or None on any I/O error.
    """
    path = Path(file_path)

    if not path.exists():
        logger.error("File not found: '%s'", file_path)
        return None

    if not path.is_file():
        logger.error("Path is not a file: '%s'", file_path)
        return None

    if path.stat().st_size > MAX_FILE_SIZE_BYTES:
        logger.warning("Sample file '%s' exceeds size limit. Skipping.", file_path)
        return None

    for encoding in (DEFAULT_ENCODING, FALLBACK_ENCODING):
        try:
            content = path.read_text(encoding=encoding)
            logger.info("Loaded disk file: '%s' (%d chars)", path.name, len(content))
            return content
        except (UnicodeDecodeError, OSError) as exc:
            logger.debug("Read failed with encoding '%s': %s", encoding, exc)

    logger.error("Failed to read '%s' with all encodings.", file_path)
    return None


def load_sample_data_directory(sample_dir: str) -> Dict[str, Optional[str]]:
    """
    Load all .txt files from the sample_data/ directory.

    Returns a structured dict with:
      - "tender": content of the first file named "tender.txt"
      - "cvs":    {display_name: content} for all cv_*.txt files

    Parameters
    ----------
    sample_dir : str
        Path to the sample_data/ directory.

    Returns
    -------
    Dict with keys "tender" (Optional[str]) and "cvs" (Dict[str, str]).
    """
    tender_content: Optional[str] = None
    cv_contents: Dict[str, str] = {}

    dir_path = Path(sample_dir)
    if not dir_path.is_dir():
        logger.error("Sample data directory not found: '%s'", sample_dir)
        return {"tender": None, "cvs": {}}

    for txt_file in sorted(dir_path.glob("*.txt")):
        content = load_file_from_disk(str(txt_file))
        if content is None:
            continue

        stem = txt_file.stem.lower()

        if stem == "tender":
            tender_content = content
        elif stem.startswith("cv_"):
            display_name = txt_file.stem.replace("cv_", "").replace("_", " ").title()
            cv_contents[display_name] = content

    logger.info(
        "Sample data loaded — tender: %s, CVs: %d",
        "OK" if tender_content else "MISSING",
        len(cv_contents),
    )

    return {"tender": tender_content, "cvs": cv_contents}


# ============================================================================
# SECTION 3: VALIDATION HELPERS
# ============================================================================

def validate_inputs(tender_text: Optional[str], cv_dict: Dict[str, str]) -> List[str]:
    """
    Validate that the inputs are non-empty before passing them to the AI engine.

    Returns a list of human-readable error messages.
    An empty list means all inputs are valid.

    Parameters
    ----------
    tender_text : Optional[str]
        The loaded tender document content.
    cv_dict : Dict[str, str]
        The loaded CV contents keyed by candidate name.

    Returns
    -------
    List[str]
        Validation error messages (empty list if inputs are valid).
    """
    errors: List[str] = []

    if not tender_text or len(tender_text.strip()) < 50:
        errors.append(
            "Tender document is missing or too short (minimum 50 characters)."
        )

    if not cv_dict:
        errors.append("At least one CV must be provided.")

    # Warn if any CV is suspiciously short (likely corrupt or empty)
    for name, content in cv_dict.items():
        if len(content.strip()) < 50:
            errors.append(f"CV for '{name}' appears to be empty or too short.")

    return errors
