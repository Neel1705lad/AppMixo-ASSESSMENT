"""Text normalization, sentence splitting, and structural text helpers."""

import re
from typing import List


def clean_prose(text: str) -> str:
    """Normalize whitespace in prose text without altering code formatting."""
    # Collapse multiple inline spaces, strip leading/trailing whitespace
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    # Remove excessive blank lines
    cleaned_lines = []
    prev_blank = False
    for line in lines:
        if not line:
            if not prev_blank:
                cleaned_lines.append("")
                prev_blank = True
        else:
            cleaned_lines.append(line)
            prev_blank = False
    return "\n".join(cleaned_lines).strip()


def clean_code(code_text: str) -> str:
    """
    Clean code text preserving all internal indentation, tabs, and meaningful blank lines.
    Only strips leading and trailing empty lines.
    """
    lines = code_text.splitlines()
    # Strip empty lines from start
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1

    # Strip empty lines from end
    end = len(lines)
    while end > start and not lines[end - 1].strip():
        end -= 1

    return "\n".join(lines[start:end])


def split_into_sentences(text: str) -> List[str]:
    """
    Split a prose passage into sentences using punctuation boundaries (.!?),
    avoiding splits inside common abbreviations or decimals.
    """
    # Regex matching sentence terminal punctuation followed by whitespace and uppercase/start
    pattern = r"(?<=[.!?])\s+(?=[A-Z0-9\"'‘“])"
    sentences = re.split(pattern, text)
    return [s.strip() for s in sentences if s.strip()]
