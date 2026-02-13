# 📦 Recursive Chunking Module — HomeoRAG

## 🎯 Objective

Split preprocessed remedy documents into smaller, overlapping chunks optimized for:
- Vector embedding generation
- Semantic retrieval
- RAG (Retrieval-Augmented Generation)

---

## 🔄 Recursive Chunking Algorithm

### What is Recursive Chunking?

Recursive chunking splits text using a **hierarchy of separators**, trying larger units first and falling back to smaller units only when necessary.

```
Hierarchy (in order of preference):
1. Paragraphs (\n\n)     → Best: Preserves complete thoughts
2. Lines (\n)            → Good: Preserves sentences
3. Sentences (. ! ?)     → OK: May split related ideas
4. Commas/semicolons     → Fallback: Splits within sentences
5. Words (space)         → Last resort: Splits phrases
6. Characters            → Emergency: Splits words
```

### Why Recursive?

| Approach | Problem |
|----------|---------|
| Fixed-size | Cuts mid-sentence, loses context |
| Sentence-only | Chunks too small or too variable |
| Paragraph-only | Chunks too large for embedding |
| **Recursive** | ✅ Balances size and semantic coherence |

---

## ⚙️ Configuration

### Default Settings

```python
CHUNKING_CONFIG = {
    "chunk_size": 512,           # Target size in characters
    "chunk_overlap": 50,         # Overlap between chunks
    "min_chunk_size": 50,        # Minimum chunk size
    "include_remedy_name": True, # Add [REMEDY] header
    "include_section_header": True  # Add [SECTION] header
}
```

### Chunk Size Guidelines

| Use Case | Chunk Size | Overlap | Rationale |
|----------|------------|---------|-----------|
| Dense retrieval | 256-512 | 50 | Fits embedding context window |
| Hybrid search | 512-768 | 100 | Balance precision/recall |
| Long-context LLM | 1024+ | 200 | More context per chunk |
| **HomeoRAG default** | **512** | **50** | Optimal for remedy sections |

---

## 📊 Output Format

### Chunk Structure

```python
@dataclass
class Chunk:
    chunk_id: str           # "abies_nigra_stomach_0_a1b2c3"
    remedy_id: str          # "abies_nigra"
    remedy_name: str        # "ABIES NIGRA"
    section: str            # "STOMACH"
    text: str               # Full chunk text with headers
    char_count: int         # 485
    word_count: int         # 72
    chunk_index: int        # 0 (within remedy)
    total_chunks: int       # 5 (for this remedy)
    start_char: int         # Position in original
    end_char: int           # Position in original
    metadata: Dict          # Additional data
```

### Chunk Text Format

```
[ABIES NIGRA] [STOMACH]
Pain in stomach always comes on after eating. Sensation of a lump 
that hurts, as if a hard-boiled egg had lodged in cardiac end of 
stomach; continual distressing constriction just above the pit of 
the stomach, as if everything were knotted up.
```

---

## 📁 Output Files

After chunking, three files are saved:

| File | Format | Purpose |
|------|--------|---------|
| `chunks.json` | JSON | Primary cache, includes all metadata |
| `chunks_readable.txt` | Text | Human-readable for inspection |
| `chunks_summary.csv` | CSV | Analysis and statistics |

### chunks.json Structure

```json
{
  "metadata": {
    "created_at": "2026-02-12T...",
    "total_chunks": 2847,
    "unique_remedies": 688,
    "stats": {
      "avg_chunk_size": 423,
      "min_chunk_size": 52,
      "max_chunk_size": 512
    }
  },
  "chunks": [
    {
      "chunk_id": "abies_canadensis_introduction_0_f3a2b1",
      "remedy_id": "abies_canadensis",
      "remedy_name": "ABIES CANADENSIS",
      "section": "INTRODUCTION",
      "text": "[ABIES CANADENSIS]\nMucous membranes...",
      "char_count": 487,
      "word_count": 71,
      ...
    }
  ]
}
```

---

## 🔧 Usage

### In Pipeline (Automatic)

```python
from src.pipeline.ingestion_pipeline import IngestionPipeline

pipeline = IngestionPipeline(
    chunk_size=512,
    chunk_overlap=50
)
remedies, chunks = pipeline.run()
```

### Standalone Chunking

```python
from src.chunking.chunking import ChunkingPipeline, ChunkStorage

# Chunk remedies
chunker = ChunkingPipeline(chunk_size=512, chunk_overlap=50)
chunks = chunker.run(remedies_dict, save_outputs=True)

# Load existing chunks
chunks, metadata = ChunkStorage.load_json("data/chunks.json")
```

### Force Re-chunking

```bash
uv run python -m src.main --force-rechunk
```

---

## 📈 Statistics (HomeoRAG)

With default settings (512 chars, 50 overlap):

| Metric | Value |
|--------|-------|
| Total remedies | 688 |
| Total chunks | ~2,800 |
| Avg chunks/remedy | ~4.1 |
| Avg chunk size | ~420 chars |
| Avg words/chunk | ~65 |

### Section Distribution

```
STOMACH: 412 chunks
HEAD: 398 chunks
RELATIONSHIP: 387 chunks
DOSE: 651 chunks (usually small)
EXTREMITIES: 342 chunks
...
```

---

## 🧠 Design Decisions

### Why Include Headers in Chunks?

```
[ABIES NIGRA] [STOMACH]
Pain in stomach always comes on...
```

**Pros:**
- Provides context for embedding model
- Helps retrieval understand remedy/section
- Improves answer attribution

**Cons:**
- Uses ~30 chars of chunk budget
- Slight token overhead

**Verdict:** ✅ Include headers (benefits outweigh costs)

### Why Overlap?

```
Chunk 1: "...hungry, faint feeling at the epigastrium."
Chunk 2: "at the epigastrium. Great appetite, craving for..."
```

**Why 50 chars?**
- Preserves sentence boundaries
- Ensures no information loss at edges
- ~10% overhead is acceptable

### Why Section-Based Chunking?

Instead of chunking entire remedy text, we chunk each section separately:

```
INTRODUCTION → [chunks]
HEAD → [chunks]
STOMACH → [chunks]
...
```

**Benefits:**
- Preserves topical coherence
- Better retrieval precision
- Enables section filtering

---

## 🔄 Caching Behavior

```
First run:
  1. Process remedies → Save preprocessed_remedies.json
  2. Chunk remedies → Save chunks.json

Subsequent runs:
  1. Load preprocessed_remedies.json ✅
  2. Load chunks.json ✅

After modifying raw data:
  1. Detects newer raw file → Reprocess
  2. Detects newer preprocessed → Rechunk
```

---

## 🚀 Next Steps

After chunking is complete:

1. **Embedding Generation** — Generate vectors for each chunk
2. **Vector Store** — Store embeddings in BigQuery/ChromaDB
3. **BM25 Index** — Build sparse index for hybrid search
4. **Retrieval** — Implement search pipeline

---

## 📚 References

- [LangChain Text Splitters](https://python.langchain.com/docs/modules/data_connection/document_transformers/)
- [Chunking Strategies for RAG](https://www.pinecone.io/learn/chunking-strategies/)
- [Recursive Character Text Splitter](https://js.langchain.com/docs/modules/data_connection/document_transformers/recursive_text_splitter)