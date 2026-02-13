"""
Production-Grade Text Preprocessing for HomeoRAG

Responsibilities:
- Structural cleaning
- Remedy-level splitting
- Section extraction
- Tokenization (NLTK-ready)
- Metadata structuring

Deterministic. No LLM involved.
"""

import re
from typing import List, Dict
from nltk.tokenize import word_tokenize


class TextPreprocessor:
    """
    Preprocesses Materia Medica text into structured remedy documents.
    """

    SECTION_PATTERN = r"\n([A-Z][A-Za-z\s]+)\.\s*––"

    REMEDY_PATTERN = r"\n([A-Z][A-Z\s\-']{3,})\n"

    def __init__(self, enable_tokenization: bool = True):
        self.enable_tokenization = enable_tokenization

    # ==========================================================
    # PUBLIC ENTRY POINT
    # ==========================================================
    def process(self, raw_text: str) -> List[Dict]:
        """
        Full preprocessing pipeline.
        """
        cleaned = self._clean_text(raw_text)
        remedies = self._split_into_remedies(cleaned)

        structured_remedies = []

        for remedy in remedies:
            sections = self._extract_sections(remedy["text"])

            document = {
                "remedy_name": remedy["name"],
                "full_text": remedy["text"],
                "sections": sections,
            }

            if self.enable_tokenization:
                document["tokens"] = self._tokenize(remedy["text"])

            structured_remedies.append(document)

        return structured_remedies

    # ==========================================================
    # CLEANING
    # ==========================================================
    def _clean_text(self, text: str) -> str:
        """
        Structural cleaning:
        - Normalize newlines
        - Remove excess whitespace
        - Normalize decorative dashes
        - Remove duplicate remedy headings
        """

        # Normalize line breaks
        text = re.sub(r"\r\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Normalize whitespace
        text = re.sub(r"[ \t]+", " ", text)

        # Normalize decorative dash
        text = re.sub(r"––", ":", text)

        # Remove duplicate consecutive remedy names
        text = re.sub(r"\n([A-Z][A-Z\s\-']{3,})\n\1\n", r"\n\1\n", text)

        return text.strip()

    # ==========================================================
    # REMEDY SPLITTING
    # ==========================================================
    def _split_into_remedies(self, text: str) -> List[Dict]:
        """
        Splits text into remedy-level documents.
        """

        matches = list(re.finditer(self.REMEDY_PATTERN, text))
        remedies = []

        for i in range(len(matches)):
            start = matches[i].start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

            remedy_name = matches[i].group(1).strip()
            remedy_text = text[start:end].strip()

            remedies.append(
                {
                    "name": remedy_name,
                    "text": remedy_text,
                }
            )

        return remedies

    # ==========================================================
    # SECTION EXTRACTION
    # ==========================================================
    def _extract_sections(self, text: str) -> Dict[str, str]:
        """
        Extract structured sections like:
        HEAD:
        STOMACH:
        MIND:
        """

        sections = {}
        matches = list(re.finditer(self.SECTION_PATTERN, text))

        for i in range(len(matches)):
            section_name = matches[i].group(1).strip().upper()
            start = matches[i].end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

            section_text = text[start:end].strip()
            sections[section_name] = section_text

        return sections

    # ==========================================================
    # TOKENIZATION
    # ==========================================================
    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenization for BM25 and lexical search.
        """

        tokens = word_tokenize(text)
        tokens = [t.lower() for t in tokens if t.isalnum()]

        return tokens
