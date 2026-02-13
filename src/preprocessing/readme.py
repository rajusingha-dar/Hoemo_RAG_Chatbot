"""
TEXT PREPROCESSING DESIGN DOCUMENT
===================================

HomeoRAG — Text Cleaning & Preprocessing

Objective:
----------
Transform raw Materia Medica text into structured, deterministic,
remedy-level documents suitable for:

- Chunking
- Embedding
- BM25 lexical retrieval
- Hybrid search
- Reranking
- Evaluation

Design Principles:
------------------
1. Deterministic (No LLM)
2. Reproducible
3. Cheap to run
4. Metadata-aware
5. Retrieval-optimized

Pipeline Overview:
------------------

Raw Text
    ↓
Structural Cleaning
    ↓
Remedy-Level Splitting
    ↓
Section Extraction
    ↓
Tokenization (Optional)
    ↓
Structured Remedy Documents


Cleaning Steps:
---------------
- Normalize line breaks
- Remove excess whitespace
- Normalize decorative dashes (–– → :)
- Remove duplicate remedy headings
- Standardize formatting

Remedy Splitting:
-----------------
Regex-based detection of ALL CAPS headings.

One Remedy = One Document

This ensures:
- Clean retrieval
- Accurate RemedyHit@K
- Explainability

Section Extraction:
-------------------
Detects section patterns like:

Head.––
Stomach.––
Mind.––

Converted internally into:

HEAD
STOMACH
MIND

Stored as metadata dictionary.

Tokenization:
-------------
NLTK word_tokenize used.

Purpose:
- Improve BM25 lexical retrieval
- Normalize token boundaries
- Remove punctuation noise

Why Not spaCy?
--------------
SpaCy is powerful but unnecessary at this stage.
Embeddings handle semantic normalization.
SpaCy may be added later for:

- Lemmatization
- Query rewriting
- NER-based metadata tagging

Output Structure:
-----------------
Each remedy document contains:

{
    "remedy_name": str,
    "full_text": str,
    "sections": Dict[str, str],
    "tokens": List[str]  # optional
}

Ready For:
----------
- Recursive Chunking (768-128)
- Hash-based Chunk IDs
- Embedding generation
- FAISS/Chroma storage
- Hybrid search (BM25 + Dense)
- RRF Fusion

Author: HomeoRAG From Scratch
"""
