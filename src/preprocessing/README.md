# 📘 Text Cleaning & Preprocessing Guide — HomeoRAG

## 🎯 Objective

Transform raw Boericke Materia Medica text into:
- **Clean** — No noise, artifacts, or inconsistencies
- **Structured** — Remedy-level documents with metadata
- **NLP-Ready** — Optimized for embeddings, BM25, and retrieval

This preprocessing stage is the foundation for chunking, vector embeddings, and hybrid search.

---

## 📊 Raw Data Analysis

Based on examining `boericke_materia_medica.txt`:

| Characteristic | Observation |
|----------------|-------------|
| **Total Lines** | ~10,837 |
| **Structure** | Remedy name → Latin/Common names → Body sections |
| **Section Headers** | `Head.––`, `Stomach.––`, `Mind.––`, etc. |
| **Decorative Punctuation** | Double dashes `––` after headers |
| **Cross-references** | `(Acon)`, `(China)`, `Compare: ...` |
| **Encoding** | UTF-8 with special characters (œ, æ) |

---

## 🧠 Why Text Cleaning Matters

**Without proper cleaning:**
- Chunking becomes unstable at remedy boundaries
- BM25 tokenization captures noise tokens
- Embeddings encode garbage characters
- Remedy splitting fails on edge cases
- Retrieval recall drops significantly

**Garbage in → Garbage out** — This is especially critical for medical/homeopathic text where precision matters.

---

## ⚖️ Library Comparison: NLTK vs spaCy vs regex

### Quick Decision Matrix

| Task | regex | NLTK | spaCy | **Recommendation** |
|------|-------|------|-------|-------------------|
| Structural cleaning | ✅ Best | ❌ | ❌ | **regex** |
| Line/pattern removal | ✅ Best | ❌ | ❌ | **regex** |
| Word tokenization | ❌ | ✅ Good | ✅ Best | **NLTK** (simpler) |
| Sentence splitting | ❌ | ✅ Good | ✅ Best | **NLTK** (punkt) |
| Lemmatization | ❌ | Basic | ✅ Best | **spaCy** (if needed) |
| Named Entity Recognition | ❌ | Basic | ✅ Best | **spaCy** |
| POS Tagging | ❌ | Basic | ✅ Best | **spaCy** |
| Memory footprint | Minimal | Small | Large | Depends on need |
| Setup complexity | None | pip install | pip + model download | Depends on need |

### 🏆 Recommended Stack for HomeoRAG

```
Phase 1 (Ingestion): regex + NLTK
Phase 2 (Advanced):  + spaCy (for query rewriting, entity extraction)
```

**Why?**
- Materia Medica has predictable structure → regex handles it well
- NLTK's punkt tokenizer is sufficient for BM25 preparation
- spaCy adds overhead without proportional benefit at ingestion stage
- Save spaCy for query-time processing (entity recognition, lemmatization)

---

## 🛠️ Installation

```bash
# Using uv (your project manager)
uv add nltk

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

# Optional: For future advanced processing
uv add spacy
python -m spacy download en_core_web_sm
```

---

## 🧹 Text Cleaning Pipeline

### Overview Flowchart

```
Raw Text
    │
    ▼
┌─────────────────────────────┐
│  Phase 1: Structural        │
│  (regex-based)              │
├─────────────────────────────┤
│  • Normalize line endings   │
│  • Remove extra whitespace  │
│  • Clean decorative chars   │
│  • Standardize punctuation  │
│  • Remove artifacts         │
└─────────────────────────────┘
    │
    ▼
┌─────────────────────────────┐
│  Phase 2: Remedy Parsing    │
│  (regex + domain logic)     │
├─────────────────────────────┤
│  • Detect remedy boundaries │
│  • Extract remedy names     │
│  • Parse synonyms           │
│  • Identify sections        │
└─────────────────────────────┘
    │
    ▼
┌─────────────────────────────┐
│  Phase 3: Linguistic        │
│  (NLTK-based)               │
├─────────────────────────────┤
│  • Tokenization for BM25    │
│  • Sentence segmentation    │
│  • (Optional) Lowercasing   │
└─────────────────────────────┘
    │
    ▼
Clean Remedy Documents
```

---

## 📋 Phase 1: Structural Cleaning (Detailed)

### 1️⃣ Normalize Line Endings

**Problem:** Mixed `\r\n` (Windows) and `\n` (Unix) line endings.

```python
text = re.sub(r"\r\n", "\n", text)
```

**Why:** Ensures consistent regex patterns across the document.

---

### 2️⃣ Collapse Multiple Newlines

**Problem:** Irregular spacing between sections (3+ consecutive newlines).

```python
text = re.sub(r"\n{3,}", "\n\n", text)
```

**Why:** Prevents chunking instability and maintains clean paragraph boundaries.

---

### 3️⃣ Remove Extra Spaces and Tabs

**Problem:** Multiple spaces, trailing spaces, tabs in middle of text.

```python
# Replace multiple spaces/tabs with single space
text = re.sub(r"[ \t]+", " ", text)

# Strip trailing whitespace per line
text = "\n".join(line.rstrip() for line in text.split("\n"))
```

**Why:** Prevents duplicate tokens in BM25 index and cleaner embeddings.

---

### 4️⃣ Clean Decorative Dashes

**Problem:** Boericke uses `––` (double en-dash) after section headers.

```
Head.––Hot, with flushed cheeks.
Stomach.––Pain in stomach...
```

**Solution Options:**

| Approach | Result | Use Case |
|----------|--------|----------|
| Remove entirely | `Head. Hot, with...` | Simplest |
| Replace with colon | `Head: Hot, with...` | Better structure |
| Replace with em-dash | `Head—Hot, with...` | Preserve style |

**Recommended:**
```python
# Replace double en-dash with colon for clean structure
text = re.sub(r"\.––", ":", text)
text = re.sub(r"––", "—", text)  # Remaining dashes → em-dash
```

---

### 5️⃣ Standardize Section Headers

**Problem:** Headers like `Head.––` need consistent formatting.

**Current format:**
```
Head.––Hot, with flushed cheeks.
Stomach.––Canine hunger...
```

**Target format (for metadata extraction):**
```
HEAD: Hot, with flushed cheeks.
STOMACH: Canine hunger...
```

```python
# Known section headers in Boericke
SECTION_HEADERS = [
    "Head", "Mind", "Eyes", "Ears", "Nose", "Face", "Mouth", 
    "Throat", "Stomach", "Abdomen", "Rectum", "Stool", "Urinary",
    "Male", "Female", "Respiratory", "Chest", "Heart", "Back",
    "Extremities", "Skin", "Sleep", "Fever", "Modalities",
    "Relationship", "Dose"
]

# Standardize headers
for header in SECTION_HEADERS:
    pattern = rf"\b{header}\s*\.?\s*––?"
    text = re.sub(pattern, f"{header.upper()}:", text, flags=re.IGNORECASE)
```

---

### 6️⃣ Handle Special Medical Characters

**Problem:** Old medical spellings with ligatures.

| Character | Unicode | Example |
|-----------|---------|---------|
| œ | U+0153 | Dyspnœa |
| æ | U+00E6 | Hæmorrhoids |

**Options:**

| Approach | Code | Tradeoff |
|----------|------|----------|
| Keep as-is | — | Authentic but may affect search |
| Normalize | `œ → oe` | Better search compatibility |

**Recommended (preserve but index both):**
```python
# Create normalized version for BM25, keep original for display
def normalize_ligatures(text: str) -> str:
    replacements = {
        "œ": "oe",
        "Œ": "OE", 
        "æ": "ae",
        "Æ": "AE"
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text
```

---

### 7️⃣ Remove Page Artifacts (If Present)

**Problem:** OCR'd documents may contain page numbers, headers, footers.

```python
# Remove standalone page numbers
text = re.sub(r"^\s*\d{1,4}\s*$", "", text, flags=re.MULTILINE)

# Remove common header/footer patterns
text = re.sub(r"^(Page \d+|MATERIA MEDICA|\d+ of \d+)\s*$", "", text, flags=re.MULTILINE | re.IGNORECASE)
```

---

### 8️⃣ Fix Common OCR Errors (Domain-Specific)

**Common issues in medical OCR:**

| Error | Correction |
|-------|------------|
| `l` → `1` | Context-dependent |
| `0` → `O` | In remedy names |
| `rn` → `m` | In words like "burning" |

```python
# Example: Fix known OCR patterns in remedy names
# Be conservative - only fix high-confidence patterns
ocr_fixes = {
    r"\bBUKNING\b": "BURNING",
    r"\bHEAKT\b": "HEART",
}
```

**⚠️ Warning:** Be very conservative with automatic corrections in medical text.

---

## 📋 Phase 2: Remedy Parsing (Detailed)

### 9️⃣ Detect Remedy Boundaries

**Pattern observed:**
```
ABIES CANADENSIS      ← All caps, remedy name
Pinus canadensis      ← Latin synonym (title case)
Hemlock Spruce        ← Common name
Mucous membranes...   ← Body text begins
```

**Robust regex pattern:**
```python
# Match remedy name: All caps, 2+ words, allows hyphens and apostrophes
REMEDY_PATTERN = r"^([A-Z][A-Z\s\-']{3,})$"

# More specific: Exclude section headers
REMEDY_PATTERN = r"^([A-Z][A-Z\s\-']+(?:\s[A-Z\-']+)*)$"
```

**Edge cases to handle:**

| Case | Example | Solution |
|------|---------|----------|
| Single word | `ABSINTHIUM` | Allow 3+ chars minimum |
| With numbers | `CALCAREA 3X` | Include \d in pattern |
| Hyphenated | `ALLIUM-SATIVUM` | Include - in pattern |
| Section headers | `MODALITIES` | Exclude known headers |

```python
def is_remedy_name(line: str, section_headers: set) -> bool:
    """Determine if a line is a remedy name."""
    line = line.strip()
    
    # Must be all uppercase
    if not line.isupper():
        return False
    
    # Minimum length
    if len(line) < 4:
        return False
    
    # Not a section header
    if line in section_headers:
        return False
    
    # Contains at least one space or is a known single-word remedy
    # Most remedies are two words (genus species)
    return True
```

---

### 🔟 Extract Remedy Metadata

**Target structure:**
```python
{
    "id": "abies_canadensis",
    "name": "ABIES CANADENSIS",
    "synonyms": ["Pinus canadensis", "Hemlock Spruce"],
    "text": "Full remedy text...",
    "sections": {
        "HEAD": "Feels light-headed, tipsy...",
        "STOMACH": "Canine hunger with torpid liver..."
    }
}
```

**Synonym detection:**
```python
def extract_synonyms(lines: List[str], start_idx: int) -> Tuple[List[str], int]:
    """Extract synonym lines following remedy name."""
    synonyms = []
    idx = start_idx
    
    while idx < len(lines):
        line = lines[idx].strip()
        
        # Stop if we hit actual content (sentence-like)
        if len(line) > 50 or line.endswith("."):
            break
            
        # Synonym: Title case, short, no punctuation
        if line and line[0].isupper() and not line.isupper():
            synonyms.append(line)
            idx += 1
        else:
            break
    
    return synonyms, idx
```

---

### 1️⃣1️⃣ Section Extraction

**Parse sections into metadata:**
```python
SECTION_PATTERN = r"^(HEAD|MIND|EYES|STOMACH|...):(.+?)(?=^[A-Z]+:|$)"

def extract_sections(text: str) -> Dict[str, str]:
    """Extract named sections from remedy text."""
    sections = {}
    pattern = r"^([A-Z]+):\s*(.+?)(?=^[A-Z]+:|\Z)"
    
    for match in re.finditer(pattern, text, re.MULTILINE | re.DOTALL):
        section_name = match.group(1)
        section_text = match.group(2).strip()
        sections[section_name] = section_text
    
    return sections
```

---

## 📋 Phase 3: Linguistic Processing (NLTK)

### 1️⃣2️⃣ Tokenization for BM25

**Why proper tokenization matters:**

Naive split:
```python
"burning, stinging pain".split()
# → ["burning,", "stinging", "pain"]  # "burning," ≠ "burning"
```

NLTK tokenization:
```python
from nltk.tokenize import word_tokenize
word_tokenize("burning, stinging pain")
# → ["burning", ",", "stinging", "pain"]  # Clean tokens
```

**Implementation:**
```python
from nltk.tokenize import word_tokenize

def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text for BM25 indexing."""
    tokens = word_tokenize(text.lower())
    # Remove pure punctuation tokens
    tokens = [t for t in tokens if t.isalnum()]
    return tokens
```

---

### 1️⃣3️⃣ Sentence Segmentation

**Use NLTK's punkt tokenizer:**
```python
from nltk.tokenize import sent_tokenize

def split_sentences(text: str) -> List[str]:
    """Split text into sentences."""
    return sent_tokenize(text)
```

**Why this matters:**
- Chunk boundaries should respect sentence boundaries
- Better context preservation in retrieved chunks

---

### 1️⃣4️⃣ Lowercasing Strategy

**⚠️ Important decision:**

| Component | Lowercase? | Reason |
|-----------|------------|--------|
| Remedy names | ❌ No | Preserve identity |
| Display text | ❌ No | Readability |
| BM25 index | ✅ Yes | Case-insensitive search |
| Query text | ✅ Yes | Match BM25 index |

**Implementation:**
```python
class RemedyDocument:
    def __init__(self, name: str, text: str):
        self.name = name  # Preserve original case
        self.text = text  # Preserve original case
        self.text_lower = text.lower()  # For BM25
```

---

### 1️⃣5️⃣ Stopword Handling

**For BM25, consider removing common stopwords:**
```python
from nltk.corpus import stopwords

# Download if needed
# nltk.download('stopwords')

STOP_WORDS = set(stopwords.words('english'))

def remove_stopwords(tokens: List[str]) -> List[str]:
    """Remove stopwords for BM25 indexing."""
    return [t for t in tokens if t not in STOP_WORDS]
```

**⚠️ Caution:** In medical text, some stopwords may be meaningful:
- "with" in "headache with nausea"
- "after" in "worse after eating"

**Recommendation:** Test with and without stopwords, measure recall.

---

### 1️⃣6️⃣ Lemmatization (Optional)

**When to use:**
- If users search "burns" but text has "burning"
- If vocabulary normalization improves recall

**spaCy implementation (for future):**
```python
import spacy

nlp = spacy.load("en_core_web_sm")

def lemmatize(text: str) -> str:
    """Lemmatize text using spaCy."""
    doc = nlp(text)
    return " ".join([token.lemma_ for token in doc])
```

**Recommendation for HomeoRAG:** Skip lemmatization initially. Modern embeddings handle morphological variations well.

---

## ✅ Final Cleaning Checklist

Before proceeding to chunking, verify:

- [ ] No `\r\n` line endings remain
- [ ] No 3+ consecutive newlines
- [ ] No multiple consecutive spaces
- [ ] Decorative dashes cleaned (`––` → `:` or removed)
- [ ] Section headers standardized (optional)
- [ ] Special characters handled (œ, æ)
- [ ] No page artifacts/numbers
- [ ] Remedy boundaries correctly detected
- [ ] No duplicate remedy headings
- [ ] No broken remedy splits
- [ ] Synonym extraction working
- [ ] Test 5-10 random remedies manually

---

## 📁 Expected Output

After preprocessing:

```
687 remedy documents (approximately)
├── Each remedy has:
│   ├── id: "abies_canadensis"
│   ├── name: "ABIES CANADENSIS"
│   ├── synonyms: ["Pinus canadensis", "Hemlock Spruce"]
│   ├── text: "Clean full text..."
│   ├── text_lower: "for bm25 indexing..."
│   └── sections: {HEAD: "...", STOMACH: "..."}
```

---

## 🚀 Recommended Implementation Order

1. **Start minimal** — Basic structural cleaning only
2. **Validate** — Check 5 random remedies
3. **Add remedy parsing** — Split and extract metadata
4. **Add NLTK tokenization** — Prepare for BM25
5. **Test end-to-end** — Run through chunking
6. **Iterate** — Fix edge cases as discovered

---

## 📚 Code Template

See `src/preprocessing/` for implementation:
- `cleaner.py` — Structural cleaning functions
- `remedy_parser.py` — Remedy boundary detection and metadata
- `text_preprocessing.py` — Main preprocessing pipeline

---

## ⚡ Performance Considerations

| Operation | Time Complexity | Memory |
|-----------|-----------------|--------|
| Regex substitution | O(n) | Low |
| NLTK tokenization | O(n) | Low |
| spaCy processing | O(n) | High (~500MB model) |
| Full pipeline | O(n) | ~2x input size |

For ~11K lines of text, preprocessing should complete in <5 seconds.

---

## 🔗 Next Steps After Preprocessing

1. **Chunking** — Recursive character splitter (768 tokens, 128 overlap)
2. **Embedding** — Generate vectors for each chunk
3. **BM25 Index** — Build sparse retrieval index
4. **Evaluation** — Test retrieval quality with sample queries

---

## 📖 References

- [NLTK Documentation](https://www.nltk.org/)
- [spaCy Documentation](https://spacy.io/)
- [Boericke Materia Medica](https://en.wikipedia.org/wiki/William_Boericke)
- [RAG Best Practices](https://docs.anthropic.com/)