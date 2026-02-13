# """
# Configuration for HomeoRAG Project

# Paths and settings for data processing pipeline.
# """

# from pathlib import Path
# import os

# # =============================================================================
# # PATH CONFIGURATION
# # =============================================================================

# # Base directory (project root)
# BASE_DIR = Path(__file__).resolve().parent.parent

# # Data directories
# DATA_DIR = BASE_DIR / "data"

# # Input paths
# DATA_PATH = DATA_DIR / "boericke_materia_medica.txt"

# # Output paths - Preprocessing
# PROCESSED_OUTPUT_PATH = DATA_DIR / "preprocessed_remedies.json"
# CLEANED_TEXT_PATH = DATA_DIR / "cleaned_text.txt"
# REMEDIES_SUMMARY_PATH = DATA_DIR / "remedies_summary.csv"

# # Output paths - Chunking
# CHUNKS_JSON_PATH = DATA_DIR / "chunks.json"
# CHUNKS_TEXT_PATH = DATA_DIR / "chunks_readable.txt"
# CHUNKS_SUMMARY_PATH = DATA_DIR / "chunks_summary.csv"

# # =============================================================================
# # PREPROCESSING SETTINGS
# # =============================================================================

# PREPROCESSING_CONFIG = {
#     # Structural cleaning
#     "normalize_ligatures": True,      # Convert œ→oe, æ→ae
#     "standardize_headers": True,      # Convert Head: → HEAD:
    
#     # Linguistic processing
#     "generate_tokens": True,          # Generate BM25 tokens
#     "remove_stopwords": False,        # Keep stopwords (medical context)
#     "min_token_length": 2,            # Minimum token length
    
#     # Caching
#     "use_cache": True,                # Use preprocessed cache if available
# }

# # =============================================================================
# # CHUNKING SETTINGS
# # =============================================================================

# CHUNKING_CONFIG = {
#     # Chunk sizing
#     "chunk_size": 512,                # Target chunk size in characters
#     "chunk_overlap": 50,              # Overlap between consecutive chunks
#     "min_chunk_size": 50,             # Minimum chunk size (smaller merged)
    
#     # Chunk content
#     "include_remedy_name": True,      # Add [REMEDY_NAME] header to chunks
#     "include_section_header": True,   # Add [SECTION] header to chunks
    
#     # Caching
#     "use_cache": True,                # Use chunks cache if available
# }

# # =============================================================================
# # SECTION HEADERS
# # =============================================================================

# # Known section headers in Boericke Materia Medica
# SECTION_HEADERS = {
#     "HEAD", "MIND", "EYES", "EARS", "NOSE", "FACE", "MOUTH",
#     "THROAT", "STOMACH", "ABDOMEN", "RECTUM", "STOOL", "URINARY",
#     "MALE", "FEMALE", "RESPIRATORY", "CHEST", "HEART", "BACK",
#     "EXTREMITIES", "SKIN", "SLEEP", "FEVER", "MODALITIES",
#     "RELATIONSHIP", "DOSE", "SEXUAL", "URINE"
# }

# # =============================================================================
# # EMBEDDING SETTINGS (for next phase)
# # =============================================================================

# EMBEDDING_CONFIG = {
#     "model": "text-embedding-gecko",  # Vertex AI embedding model
#     "dimension": 768,                 # Embedding dimension
#     "batch_size": 100,                # Batch size for embedding
# }

# # =============================================================================
# # RETRIEVAL SETTINGS (for next phase)
# # =============================================================================

# RETRIEVAL_CONFIG = {
#     "top_k": 10,                      # Number of results to retrieve
#     "similarity_threshold": 0.7,      # Minimum similarity score
#     "use_hybrid": True,               # Use hybrid search (dense + sparse)
#     "bm25_weight": 0.3,               # Weight for BM25 in hybrid search
#     "dense_weight": 0.7,              # Weight for dense retrieval
# }



# # New imports
# from dotenv import load_dotenv

# # Load .env file
# load_dotenv(BASE_DIR / ".env")

# # OpenAI settings
# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# LLM_CONFIG = {
#     "model": "gpt-4o-mini",
#     "temperature": 0.3,
#     "max_tokens": 1024,
# }




"""
Configuration for HomeoRAG Project

Paths and settings for data processing pipeline.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# =============================================================================
# LOAD ENVIRONMENT VARIABLES
# =============================================================================

# Load .env file from project root
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# =============================================================================
# PATH CONFIGURATION
# =============================================================================

# Data directories
DATA_DIR = BASE_DIR / "data"

# Input paths
DATA_PATH = DATA_DIR / "boericke_materia_medica.txt"

# Output paths - Preprocessing
PROCESSED_OUTPUT_PATH = DATA_DIR / "preprocessed_remedies.json"
CLEANED_TEXT_PATH = DATA_DIR / "cleaned_text.txt"
REMEDIES_SUMMARY_PATH = DATA_DIR / "remedies_summary.csv"

# Output paths - Chunking
CHUNKS_JSON_PATH = DATA_DIR / "chunks.json"
CHUNKS_TEXT_PATH = DATA_DIR / "chunks_readable.txt"
CHUNKS_SUMMARY_PATH = DATA_DIR / "chunks_summary.csv"

# Output paths - Vector Store
CHROMA_PERSIST_DIR = DATA_DIR / "chroma_db"

# =============================================================================
# OPENAI SETTINGS
# =============================================================================

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

LLM_CONFIG = {
    # Model selection
    # Options: gpt-4o-mini (cheapest), gpt-4o (best), gpt-3.5-turbo (legacy)
    "model": "gpt-4o-mini",
    
    # Generation parameters
    "temperature": 0.3,          # 0.0-1.0, lower = more focused
    "max_tokens": 1024,          # Max response length
    
    # Cost per 1M tokens (for tracking)
    "pricing": {
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    }
}

# =============================================================================
# PREPROCESSING SETTINGS
# =============================================================================

PREPROCESSING_CONFIG = {
    # Structural cleaning
    "normalize_ligatures": True,      # Convert œ→oe, æ→ae
    "standardize_headers": True,      # Convert Head: → HEAD:
    
    # Linguistic processing
    "generate_tokens": True,          # Generate BM25 tokens
    "remove_stopwords": False,        # Keep stopwords (medical context)
    "min_token_length": 2,            # Minimum token length
    
    # Caching
    "use_cache": True,                # Use preprocessed cache if available
}

# =============================================================================
# CHUNKING SETTINGS
# =============================================================================

CHUNKING_CONFIG = {
    # Chunk sizing
    "chunk_size": 512,                # Target chunk size in characters
    "chunk_overlap": 50,              # Overlap between consecutive chunks
    "min_chunk_size": 50,             # Minimum chunk size (smaller merged)
    
    # Chunk content
    "include_remedy_name": True,      # Add [REMEDY_NAME] header to chunks
    "include_section_header": True,   # Add [SECTION] header to chunks
    
    # Caching
    "use_cache": True,                # Use chunks cache if available
}

# =============================================================================
# SECTION HEADERS
# =============================================================================

# Known section headers in Boericke Materia Medica
SECTION_HEADERS = {
    "HEAD", "MIND", "EYES", "EARS", "NOSE", "FACE", "MOUTH",
    "THROAT", "STOMACH", "ABDOMEN", "RECTUM", "STOOL", "URINARY",
    "MALE", "FEMALE", "RESPIRATORY", "CHEST", "HEART", "BACK",
    "EXTREMITIES", "SKIN", "SLEEP", "FEVER", "MODALITIES",
    "RELATIONSHIP", "DOSE", "SEXUAL", "URINE"
}

# =============================================================================
# EMBEDDING SETTINGS
# =============================================================================

EMBEDDING_CONFIG = {
    "model": "text-embedding-3-small",  # OpenAI embedding model
    "dimension": 1536,                   # Embedding dimension
    "batch_size": 100,                   # Batch size for embedding
}

# =============================================================================
# RETRIEVAL SETTINGS
# =============================================================================

RETRIEVAL_CONFIG = {
    "top_k": 5,                       # Number of results to retrieve
    "similarity_threshold": 0.7,      # Minimum similarity score
    "use_hybrid": True,               # Use hybrid search (dense + sparse)
    "bm25_weight": 0.3,               # Weight for BM25 in hybrid search
    "dense_weight": 0.7,              # Weight for dense retrieval
}


# =============================================================================
# VALIDATION
# =============================================================================

def validate_config():
    """Validate configuration on startup"""
    errors = []
    
    if not OPENAI_API_KEY:
        errors.append("OPENAI_API_KEY not found in .env file")
    
    if not DATA_PATH.exists():
        errors.append(f"Data file not found: {DATA_PATH}")
    
    return errors


if __name__ == "__main__":
    # Quick config check
    print("=" * 50)
    print("🔧 HomeoRAG Configuration Check")
    print("=" * 50)
    
    print(f"\n📁 Base Directory: {BASE_DIR}")
    print(f"📁 Data Directory: {DATA_DIR}")
    
    print(f"\n🔑 OpenAI API Key: {'✅ Set' if OPENAI_API_KEY else '❌ Not set'}")
    print(f"🤖 LLM Model: {LLM_CONFIG['model']}")
    
    errors = validate_config()
    if errors:
        print("\n⚠️ Configuration Issues:")
        for error in errors:
            print(f"   - {error}")
    else:
        print("\n✅ Configuration valid!")