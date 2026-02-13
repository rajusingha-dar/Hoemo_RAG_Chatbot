# 🔍 Retrieval API & Reranking Guide

## 📁 Files to Add

| File | Location |
|------|----------|
| `reranker.py` | `src/retrieval/reranker.py` |
| `retrieval_api.py` | `src/retrieval/retrieval_api.py` |
| `test_api.py` | Project root (for testing) |

## 🚀 Quick Setup

### 1. Create Folder and Install Dependencies

```powershell
# Create retrieval folder
mkdir src\retrieval -Force
New-Item src\retrieval\__init__.py -Force

# Install dependencies
uv add fastapi uvicorn sentence-transformers requests
```

### 2. Start the API Server

```powershell
# Start API (with reranker)
uv run python -m src.retrieval.retrieval_api

# Start API (without reranker - faster startup)
uv run python -m src.retrieval.retrieval_api --no-reranker

# Custom port
uv run python -m src.retrieval.retrieval_api --port 8000
```

### 3. Test the API

Open another terminal:

```powershell
# Health check
uv run python test_api.py --health

# Basic search
uv run python test_api.py --search "stomach pain burning"

# Search with reranking (higher quality)
uv run python test_api.py --search "stomach pain burning" --rerank

# Hybrid search (best quality)
uv run python test_api.py --search "stomach pain burning" --hybrid

# Filter by section
uv run python test_api.py --search "pain" --section STOMACH --rerank
```

---

## 🌐 API Endpoints

### Base URL: `http://localhost:8080`

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/stats` | GET | Collection statistics |
| `/search` | POST | Basic semantic search |
| `/search/rerank` | POST | Search with cross-encoder reranking |
| `/search/hybrid` | POST | Hybrid search (vector + rerank) |
| `/docs` | GET | Swagger UI documentation |
| `/redoc` | GET | ReDoc documentation |

### Request Body (for POST endpoints)

```json
{
    "query": "stomach pain after eating",
    "top_k": 10,
    "section_filter": "STOMACH",
    "remedy_filter": null
}
```

### Response Format

```json
{
    "query": "stomach pain after eating",
    "total_results": 10,
    "search_time_ms": 125.5,
    "reranking_applied": true,
    "results": [
        {
            "chunk_id": "physostigma_venenosum_stomach_0_abc123",
            "remedy_id": "physostigma_venenosum",
            "remedy_name": "PHYSOSTIGMA VENENOSUM",
            "section": "STOMACH",
            "text": "[PHYSOSTIGMA VENENOSUM] [STOMACH]\nGreat pain immediately after eating...",
            "similarity": 0.552,
            "rerank_score": 2.847,
            "hybrid_score": 0.812,
            "rank": 1
        }
    ]
}
```

---

## 🔄 Search Methods Comparison

| Method | Speed | Quality | Use Case |
|--------|-------|---------|----------|
| `/search` | ⚡ Fast (~50ms) | Good | Quick lookups, autocomplete |
| `/search/rerank` | 🔄 Medium (~200ms) | Better | Standard search |
| `/search/hybrid` | 🐢 Slower (~300ms) | Best | Critical searches |

### How Reranking Works

```
Query: "burning stomach pain after eating"

Step 1: Vector Search (retrieve 50 candidates)
        ↓ 
        Uses embedding similarity
        Fast but coarse ranking

Step 2: Cross-Encoder Reranking (rerank to top 10)
        ↓
        Processes query+document pairs together
        More accurate relevance scores

Step 3: Return top 10 reranked results
```

### Hybrid Scoring Formula

```
hybrid_score = (0.3 × vector_similarity) + (0.7 × normalized_rerank_score)
```

---

## 🧪 cURL Examples

```bash
# Health check
curl http://localhost:8080/health

# Basic search
curl -X POST http://localhost:8080/search \
  -H "Content-Type: application/json" \
  -d '{"query": "headache with vertigo", "top_k": 5}'

# Reranked search
curl -X POST http://localhost:8080/search/rerank \
  -H "Content-Type: application/json" \
  -d '{"query": "anxiety fear of death", "top_k": 10}'

# Hybrid search with section filter
curl -X POST http://localhost:8080/search/hybrid \
  -H "Content-Type: application/json" \
  -d '{"query": "burning pain", "top_k": 5, "section_filter": "STOMACH"}'
```

---

## 🐍 Python Client Example

```python
import requests

def search_remedies(query: str, rerank: bool = True) -> list:
    """Search for remedies matching the query."""
    endpoint = "http://localhost:8080/search/rerank" if rerank else "http://localhost:8080/search"
    
    response = requests.post(endpoint, json={
        "query": query,
        "top_k": 10
    })
    
    data = response.json()
    return data["results"]

# Usage
results = search_remedies("stomach pain after eating")
for r in results[:3]:
    print(f"{r['remedy_name']}: {r['rerank_score']:.2f}")
```

---

## ⚙️ Reranker Models

| Model | Size | Speed | Quality | Recommended |
|-------|------|-------|---------|-------------|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 22M | ⚡ Fast | Good | ✅ Default |
| `cross-encoder/ms-marco-MiniLM-L-12-v2` | 33M | 🔄 Medium | Better | |
| `BAAI/bge-reranker-base` | 278M | 🐢 Slow | Great | |
| `BAAI/bge-reranker-large` | 560M | 🐌 Very Slow | Best | For accuracy |

To change the model, edit `retrieval_api.py`:

```python
service = RetrievalService(
    enable_reranker=True,
    reranker_model="BAAI/bge-reranker-base"  # Change model here
)
```

---

## 📊 Performance Tips

1. **First request is slow** - Model loading takes 5-10 seconds
2. **Subsequent requests are fast** - Models stay in memory
3. **Use `/search` for autocomplete** - Fastest option
4. **Use `/search/hybrid` for final results** - Best quality
5. **Filter by section** - Reduces search space, faster results

---

## 🔗 Next Steps

1. **Add LLM Generation** - Use retrieved chunks to generate answers
2. **Build Chat UI** - Streamlit or Gradio interface
3. **Add Caching** - Redis for repeated queries
4. **Deploy** - Docker container for production