"""
Text Preprocessing Module for HomeoRAG

This module handles all text cleaning, normalization, and remedy parsing
for the Boericke Materia Medica dataset.

Pipeline:
    1. Structural Cleaning (regex-based)
    2. Remedy Parsing (boundary detection, metadata extraction)
    3. Linguistic Processing (NLTK tokenization for BM25)
    4. Save/Load (JSON persistence for reuse)

Author: HomeoRAG Team
"""

import re
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, field, asdict

# NLTK imports - ensure punkt is downloaded
try:
    import nltk
    from nltk.tokenize import word_tokenize, sent_tokenize
    
    # Download required NLTK data silently
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    print("⚠️ NLTK not installed. Run: uv add nltk")


# =============================================================================
# CONSTANTS
# =============================================================================

# Known section headers in Boericke Materia Medica
SECTION_HEADERS: Set[str] = {
    "HEAD", "MIND", "EYES", "EARS", "NOSE", "FACE", "MOUTH",
    "THROAT", "STOMACH", "ABDOMEN", "RECTUM", "STOOL", "URINARY",
    "MALE", "FEMALE", "RESPIRATORY", "CHEST", "HEART", "BACK",
    "EXTREMITIES", "SKIN", "SLEEP", "FEVER", "MODALITIES",
    "RELATIONSHIP", "DOSE", "SEXUAL", "URINE"
}

# Ligature replacements for normalization
LIGATURE_MAP: Dict[str, str] = {
    "œ": "oe",
    "Œ": "OE",
    "æ": "ae",
    "Æ": "AE",
}


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class RemedyDocument:
    """
    Represents a single remedy from Materia Medica.
    
    Attributes:
        id: Unique identifier (lowercase, underscored)
        name: Original remedy name (ALL CAPS)
        synonyms: List of alternative names (Latin, common names)
        text: Full cleaned text of the remedy
        text_normalized: Lowercase text with ligatures normalized (for BM25)
        sections: Dict mapping section names to their content
        tokens: Tokenized text for BM25 (optional, computed on demand)
    """
    id: str
    name: str
    synonyms: List[str] = field(default_factory=list)
    text: str = ""
    text_normalized: str = ""
    sections: Dict[str, str] = field(default_factory=dict)
    tokens: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "name": self.name,
            "synonyms": self.synonyms,
            "text": self.text,
            "text_normalized": self.text_normalized,
            "sections": self.sections,
            "tokens": self.tokens,
        }


# =============================================================================
# STRUCTURAL CLEANER
# =============================================================================

class StructuralCleaner:
    """
    Handles Phase 1: Structural cleaning using regex.
    
    Responsibilities:
        - Normalize line endings
        - Remove extra whitespace
        - Clean decorative punctuation
        - Handle special characters
        - Remove artifacts
    """
    
    def __init__(self, normalize_ligatures: bool = True, 
                 standardize_headers: bool = True):
        """
        Initialize the structural cleaner.
        
        Args:
            normalize_ligatures: Whether to convert œ→oe, æ→ae
            standardize_headers: Whether to convert "Head.––" to "HEAD:"
        """
        self.normalize_ligatures = normalize_ligatures
        self.standardize_headers = standardize_headers
    
    def clean(self, text: str) -> str:
        """
        Apply all structural cleaning steps.
        
        Args:
            text: Raw input text
            
        Returns:
            Cleaned text
        """
        print("🧹 Phase 1: Structural Cleaning...")
        
        # Step 1: Normalize line endings
        text = self._normalize_line_endings(text)
        
        # Step 2: Remove extra whitespace
        text = self._clean_whitespace(text)
        
        # Step 3: Clean decorative dashes
        text = self._clean_decorative_dashes(text)
        
        # Step 4: Handle special characters/ligatures
        if self.normalize_ligatures:
            text = self._normalize_special_chars(text)
        
        # Step 5: Standardize section headers
        if self.standardize_headers:
            text = self._standardize_section_headers(text)
        
        # Step 6: Remove page artifacts
        text = self._remove_artifacts(text)
        
        # Step 7: Final cleanup
        text = self._final_cleanup(text)
        
        print("✅ Structural cleaning complete.")
        return text
    
    def _normalize_line_endings(self, text: str) -> str:
        """Convert Windows line endings to Unix."""
        return text.replace("\r\n", "\n").replace("\r", "\n")
    
    def _clean_whitespace(self, text: str) -> str:
        """Remove extra spaces, tabs, and collapse multiple newlines."""
        # Replace tabs and multiple spaces with single space
        text = re.sub(r"[ \t]+", " ", text)
        
        # Collapse 3+ newlines to 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        
        # Strip trailing whitespace per line
        lines = [line.rstrip() for line in text.split("\n")]
        return "\n".join(lines)
    
    def _clean_decorative_dashes(self, text: str) -> str:
        """
        Clean decorative dashes used in Boericke.
        
        Patterns:
            "Head.––" → "Head:"
            "––" (standalone) → "—"
        """
        # Pattern: Section header followed by .–– 
        # e.g., "Head.––Hot, with flushed cheeks"
        text = re.sub(r"\.––\s*", ": ", text)
        text = re.sub(r"\.—\s*", ": ", text)
        
        # Standalone double dashes → em-dash
        text = re.sub(r"––", "—", text)
        
        # Clean up double em-dashes
        text = re.sub(r"——+", "—", text)
        
        return text
    
    def _normalize_special_chars(self, text: str) -> str:
        """Normalize ligatures and special medical characters."""
        for old, new in LIGATURE_MAP.items():
            text = text.replace(old, new)
        return text
    
    def _standardize_section_headers(self, text: str) -> str:
        """
        Standardize section headers to uppercase with colon.
        
        "Head: Hot, with..." → "HEAD: Hot, with..."
        """
        for header in SECTION_HEADERS:
            # Match variations: "Head:", "head:", "HEAD:"
            pattern = rf"\b({header})\s*:\s*"
            text = re.sub(pattern, f"{header.upper()}: ", text, flags=re.IGNORECASE)
        
        return text
    
    def _remove_artifacts(self, text: str) -> str:
        """Remove page numbers and other artifacts."""
        # Remove standalone page numbers
        text = re.sub(r"^\s*\d{1,4}\s*$", "", text, flags=re.MULTILINE)
        
        # Remove common header/footer patterns
        text = re.sub(
            r"^(Page \d+|MATERIA MEDICA|\d+ of \d+)\s*$", 
            "", 
            text, 
            flags=re.MULTILINE | re.IGNORECASE
        )
        
        return text
    
    def _final_cleanup(self, text: str) -> str:
        """Final cleanup pass."""
        # Remove leading/trailing whitespace
        text = text.strip()
        
        # Ensure no more than 2 consecutive newlines
        text = re.sub(r"\n{3,}", "\n\n", text)
        
        return text


# =============================================================================
# REMEDY PARSER
# =============================================================================

class RemedyParser:
    """
    Handles Phase 2: Remedy parsing and metadata extraction.
    
    Responsibilities:
        - Detect remedy boundaries
        - Extract remedy names and synonyms
        - Parse section content
        - Generate unique IDs
    """
    
    def __init__(self):
        """Initialize the remedy parser."""
        # Pattern for remedy names (ALL CAPS, 4+ chars, allows hyphens/apostrophes)
        self.remedy_pattern = re.compile(
            r"^([A-Z][A-Z\s\-'\.]+)$"
        )
    
    def parse(self, text: str) -> List[RemedyDocument]:
        """
        Parse cleaned text into remedy documents.
        
        Args:
            text: Cleaned text from StructuralCleaner
            
        Returns:
            List of RemedyDocument objects
        """
        print("🔎 Phase 2: Parsing Remedies...")
        
        lines = text.split("\n")
        remedies = []
        
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            
            # Check if this line is a remedy name
            if self._is_remedy_name(line):
                remedy, consumed = self._extract_remedy(lines, i)
                if remedy:
                    remedies.append(remedy)
                i += consumed
            else:
                i += 1
        
        print(f"✅ Total remedies parsed: {len(remedies)}")
        return remedies
    
    def _is_remedy_name(self, line: str) -> bool:
        """
        Determine if a line is a remedy name.
        
        Criteria:
            - All uppercase
            - At least 4 characters
            - Not a known section header
            - Matches remedy pattern
        """
        if not line:
            return False
        
        # Must be mostly uppercase (allow some punctuation)
        alpha_chars = [c for c in line if c.isalpha()]
        if not alpha_chars:
            return False
        
        if not all(c.isupper() for c in alpha_chars):
            return False
        
        # Minimum length
        if len(line) < 4:
            return False
        
        # Not a section header
        if line.upper().rstrip(":") in SECTION_HEADERS:
            return False
        
        # Check pattern match
        return bool(self.remedy_pattern.match(line))
    
    def _extract_remedy(self, lines: List[str], start_idx: int) -> Tuple[Optional[RemedyDocument], int]:
        """
        Extract a complete remedy starting from the given index.
        
        Args:
            lines: All lines of text
            start_idx: Index of the remedy name line
            
        Returns:
            Tuple of (RemedyDocument or None, number of lines consumed)
        """
        remedy_name = lines[start_idx].strip()
        idx = start_idx + 1
        
        # Extract synonyms (lines before main content)
        synonyms, idx = self._extract_synonyms(lines, idx)
        
        # Find the end of this remedy (start of next remedy or end of file)
        content_lines = []
        while idx < len(lines):
            line = lines[idx].strip()
            
            # Check if we've hit the next remedy
            if self._is_remedy_name(line):
                break
            
            content_lines.append(lines[idx])
            idx += 1
        
        # Build the remedy text
        text = "\n".join(content_lines).strip()
        
        # Skip if no content
        if not text:
            return None, idx - start_idx
        
        # Extract sections
        sections = self._extract_sections(text)
        
        # Create the document
        remedy = RemedyDocument(
            id=self._generate_id(remedy_name),
            name=remedy_name,
            synonyms=synonyms,
            text=text,
            text_normalized=text.lower(),
            sections=sections,
        )
        
        return remedy, idx - start_idx
    
    def _extract_synonyms(self, lines: List[str], start_idx: int) -> Tuple[List[str], int]:
        """
        Extract synonym lines following a remedy name.
        
        Synonyms are typically:
            - Title case (not all caps)
            - Short (< 50 chars)
            - Don't end with periods (not sentences)
        """
        synonyms = []
        idx = start_idx
        
        while idx < len(lines):
            line = lines[idx].strip()
            
            if not line:
                idx += 1
                continue
            
            # Stop if all caps (next remedy or section)
            if line.isupper():
                break
            
            # Stop if it looks like content (long or ends with period containing multiple words)
            if len(line) > 60:
                break
            
            # Stop if it contains section indicators
            if any(header + ":" in line.upper() for header in SECTION_HEADERS):
                break
            
            # Synonym: Title case, short, descriptive
            # e.g., "Pinus canadensis", "Hemlock Spruce", "Black Spruce"
            words = line.split()
            if words and words[0][0].isupper() and not line.isupper():
                # Additional check: not a sentence (no verb-like patterns)
                if len(words) <= 5 and not line.endswith(('.', '!', '?')):
                    synonyms.append(line)
                    idx += 1
                    continue
            
            break
        
        return synonyms, idx
    
    def _extract_sections(self, text: str) -> Dict[str, str]:
        """
        Extract named sections from remedy text.
        
        Sections are marked as "SECTION: content"
        """
        sections = {}
        
        # Build pattern for all known headers
        headers_pattern = "|".join(SECTION_HEADERS)
        pattern = rf"({headers_pattern}):\s*"
        
        # Split by section headers
        parts = re.split(pattern, text, flags=re.IGNORECASE)
        
        # parts will be: [intro, HEADER1, content1, HEADER2, content2, ...]
        i = 1
        while i < len(parts) - 1:
            header = parts[i].upper()
            content = parts[i + 1].strip()
            
            # Clean the content (remove next section's header if accidentally included)
            content = re.split(rf"(?={headers_pattern}:)", content, flags=re.IGNORECASE)[0]
            
            if header in SECTION_HEADERS:
                sections[header] = content.strip()
            
            i += 2
        
        return sections
    
    def _generate_id(self, name: str) -> str:
        """
        Generate a unique ID from remedy name.
        
        "ABIES CANADENSIS" → "abies_canadensis"
        """
        # Lowercase
        id_str = name.lower()
        
        # Replace spaces and hyphens with underscore
        id_str = re.sub(r"[\s\-]+", "_", id_str)
        
        # Remove non-alphanumeric (except underscore)
        id_str = re.sub(r"[^a-z0-9_]", "", id_str)
        
        # Remove multiple underscores
        id_str = re.sub(r"_+", "_", id_str)
        
        return id_str.strip("_")


# =============================================================================
# LINGUISTIC PROCESSOR
# =============================================================================

class LinguisticProcessor:
    """
    Handles Phase 3: Linguistic processing using NLTK.
    
    Responsibilities:
        - Tokenization for BM25
        - Sentence segmentation
        - Optional: stopword removal, lowercasing
    """
    
    def __init__(self, remove_stopwords: bool = False, 
                 lowercase: bool = True,
                 min_token_length: int = 2):
        """
        Initialize the linguistic processor.
        
        Args:
            remove_stopwords: Whether to remove common stopwords
            lowercase: Whether to lowercase tokens
            min_token_length: Minimum token length to keep
        """
        self.remove_stopwords = remove_stopwords
        self.lowercase = lowercase
        self.min_token_length = min_token_length
        
        # Load stopwords if needed
        self.stopwords: Set[str] = set()
        if remove_stopwords and NLTK_AVAILABLE:
            try:
                nltk.download('stopwords', quiet=True)
                from nltk.corpus import stopwords
                self.stopwords = set(stopwords.words('english'))
            except Exception:
                print("⚠️ Could not load stopwords")
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text for BM25 indexing.
        
        Args:
            text: Input text
            
        Returns:
            List of tokens
        """
        if not NLTK_AVAILABLE:
            # Fallback to simple tokenization
            return self._simple_tokenize(text)
        
        # Try NLTK tokenization, fallback if data not available
        try:
            tokens = word_tokenize(text)
        except LookupError:
            # NLTK data not downloaded, use fallback
            return self._simple_tokenize(text)
        
        # Process tokens
        processed = []
        for token in tokens:
            # Lowercase if configured
            if self.lowercase:
                token = token.lower()
            
            # Skip non-alphanumeric
            if not token.isalnum():
                continue
            
            # Skip short tokens
            if len(token) < self.min_token_length:
                continue
            
            # Skip stopwords if configured
            if self.remove_stopwords and token.lower() in self.stopwords:
                continue
            
            processed.append(token)
        
        return processed
    
    def _simple_tokenize(self, text: str) -> List[str]:
        """Fallback simple tokenization without NLTK."""
        # Basic word splitting
        tokens = re.findall(r'\b\w+\b', text.lower() if self.lowercase else text)
        
        # Filter
        return [t for t in tokens 
                if len(t) >= self.min_token_length 
                and (not self.remove_stopwords or t not in self.stopwords)]
    
    def segment_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.
        
        Args:
            text: Input text
            
        Returns:
            List of sentences
        """
        if not NLTK_AVAILABLE:
            # Fallback: split on period + space
            return re.split(r'(?<=[.!?])\s+', text)
        
        try:
            return sent_tokenize(text)
        except LookupError:
            # NLTK data not downloaded, use fallback
            return re.split(r'(?<=[.!?])\s+', text)
    
    def process_remedy(self, remedy: RemedyDocument) -> RemedyDocument:
        """
        Apply linguistic processing to a remedy document.
        
        Args:
            remedy: RemedyDocument to process
            
        Returns:
            Updated RemedyDocument with tokens
        """
        remedy.tokens = self.tokenize(remedy.text)
        return remedy


# =============================================================================
# MAIN PREPROCESSOR
# =============================================================================

class TextPreprocessor:
    """
    Main preprocessing pipeline orchestrator.
    
    Combines:
        - StructuralCleaner (Phase 1)
        - RemedyParser (Phase 2)
        - LinguisticProcessor (Phase 3)
    """
    
    def __init__(self, 
                 normalize_ligatures: bool = True,
                 standardize_headers: bool = True,
                 remove_stopwords: bool = False,
                 generate_tokens: bool = True):
        """
        Initialize the preprocessor.
        
        Args:
            normalize_ligatures: Convert œ→oe, æ→ae
            standardize_headers: Convert section headers to uppercase
            remove_stopwords: Remove common stopwords for BM25
            generate_tokens: Generate BM25 tokens
        """
        self.cleaner = StructuralCleaner(
            normalize_ligatures=normalize_ligatures,
            standardize_headers=standardize_headers
        )
        self.parser = RemedyParser()
        self.linguistic = LinguisticProcessor(
            remove_stopwords=remove_stopwords
        )
        self.generate_tokens = generate_tokens
    
    def clean_text(self, text: str) -> str:
        """
        Apply structural cleaning only (Phase 1).
        
        Args:
            text: Raw input text
            
        Returns:
            Cleaned text
        """
        return self.cleaner.clean(text)
    
    def split_into_remedies(self, text: str) -> List[Dict]:
        """
        Split cleaned text into remedy dictionaries.
        
        Backward-compatible method matching original interface.
        
        Args:
            text: Cleaned text
            
        Returns:
            List of remedy dictionaries
        """
        remedies = self.parser.parse(text)
        return [r.to_dict() for r in remedies]
    
    def process(self, text: str) -> List[RemedyDocument]:
        """
        Run full preprocessing pipeline.
        
        Args:
            text: Raw input text
            
        Returns:
            List of RemedyDocument objects
        """
        print("\n" + "="*60)
        print("🚀 Starting Text Preprocessing Pipeline")
        print("="*60 + "\n")
        
        # Phase 1: Structural Cleaning
        cleaned_text = self.cleaner.clean(text)
        
        # Phase 2: Remedy Parsing
        remedies = self.parser.parse(cleaned_text)
        
        # Phase 3: Linguistic Processing
        if self.generate_tokens:
            print("📝 Phase 3: Linguistic Processing...")
            for remedy in remedies:
                self.linguistic.process_remedy(remedy)
            print(f"✅ Tokens generated for {len(remedies)} remedies.")
        
        print("\n" + "="*60)
        print("🎉 Preprocessing Complete!")
        print(f"   Total remedies: {len(remedies)}")
        print("="*60 + "\n")
        
        return remedies
    
    def process_to_dict(self, text: str) -> List[Dict]:
        """
        Run full pipeline and return dictionaries.
        
        Args:
            text: Raw input text
            
        Returns:
            List of remedy dictionaries
        """
        remedies = self.process(text)
        return [r.to_dict() for r in remedies]
    
    # =========================================================================
    # SAVE / LOAD METHODS
    # =========================================================================
    
    def save(self, remedies: List[RemedyDocument], output_path: str) -> str:
        """
        Save preprocessed remedies to JSON file.
        
        Args:
            remedies: List of RemedyDocument objects
            output_path: Path to save JSON file
            
        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Build output data with metadata
        output_data = {
            "metadata": {
                "created_at": datetime.now().isoformat(),
                "total_remedies": len(remedies),
                "preprocessing_version": "1.0.0",
                "settings": {
                    "normalize_ligatures": self.cleaner.normalize_ligatures,
                    "standardize_headers": self.cleaner.standardize_headers,
                    "generate_tokens": self.generate_tokens,
                    "remove_stopwords": self.linguistic.remove_stopwords,
                }
            },
            "remedies": [r.to_dict() for r in remedies]
        }
        
        # Save to JSON
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Saved {len(remedies)} remedies to: {output_path}")
        return str(output_path)
    
    @staticmethod
    def load(input_path: str) -> Tuple[List[RemedyDocument], Dict]:
        """
        Load preprocessed remedies from JSON file.
        
        Args:
            input_path: Path to JSON file
            
        Returns:
            Tuple of (List of RemedyDocument objects, metadata dict)
        """
        input_path = Path(input_path)
        
        if not input_path.exists():
            raise FileNotFoundError(f"Preprocessed file not found: {input_path}")
        
        print(f"📂 Loading preprocessed data from: {input_path}")
        
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        metadata = data.get("metadata", {})
        remedies_data = data.get("remedies", [])
        
        # Convert dicts back to RemedyDocument objects
        remedies = []
        for r in remedies_data:
            remedy = RemedyDocument(
                id=r["id"],
                name=r["name"],
                synonyms=r.get("synonyms", []),
                text=r.get("text", ""),
                text_normalized=r.get("text_normalized", ""),
                sections=r.get("sections", {}),
                tokens=r.get("tokens", []),
            )
            remedies.append(remedy)
        
        print(f"✅ Loaded {len(remedies)} remedies")
        print(f"   Created: {metadata.get('created_at', 'Unknown')}")
        print(f"   Version: {metadata.get('preprocessing_version', 'Unknown')}")
        
        return remedies, metadata
    
    def process_and_save(self, text: str, output_path: str) -> List[RemedyDocument]:
        """
        Run full pipeline and save results.
        
        Args:
            text: Raw input text
            output_path: Path to save JSON file
            
        Returns:
            List of RemedyDocument objects
        """
        remedies = self.process(text)
        self.save(remedies, output_path)
        return remedies
    
    @staticmethod
    def load_if_exists(preprocessed_path: str, 
                       raw_text_path: Optional[str] = None) -> Tuple[Optional[List[RemedyDocument]], bool]:
        """
        Load preprocessed data if it exists, otherwise return None.
        
        Useful for conditional loading in pipelines.
        
        Args:
            preprocessed_path: Path to preprocessed JSON file
            raw_text_path: Optional path to raw text (for freshness check)
            
        Returns:
            Tuple of (remedies or None, was_loaded bool)
        """
        preprocessed_path = Path(preprocessed_path)
        
        if not preprocessed_path.exists():
            print(f"⚠️ No preprocessed file found at: {preprocessed_path}")
            return None, False
        
        # Optional: Check if raw text is newer than preprocessed
        if raw_text_path:
            raw_path = Path(raw_text_path)
            if raw_path.exists():
                raw_mtime = raw_path.stat().st_mtime
                prep_mtime = preprocessed_path.stat().st_mtime
                
                if raw_mtime > prep_mtime:
                    print(f"⚠️ Raw text is newer than preprocessed file. Re-processing recommended.")
                    return None, False
        
        try:
            remedies, metadata = TextPreprocessor.load(preprocessed_path)
            return remedies, True
        except Exception as e:
            print(f"❌ Error loading preprocessed file: {e}")
            return None, False
    
    def save_cleaned_text(self, remedies: List[RemedyDocument], output_path: str) -> str:
        """
        Save cleaned text as plain text file (one remedy per section).
        
        Useful for inspection or downstream processing.
        
        Args:
            remedies: List of RemedyDocument objects
            output_path: Path to save text file
            
        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            for remedy in remedies:
                f.write("="*60 + "\n")
                f.write(f"{remedy.name}\n")
                f.write("="*60 + "\n")
                if remedy.synonyms:
                    f.write(f"Synonyms: {', '.join(remedy.synonyms)}\n")
                f.write("\n")
                f.write(remedy.text)
                f.write("\n\n")
        
        print(f"📄 Saved cleaned text to: {output_path}")
        return str(output_path)
    
    def save_all_formats(self, remedies: List[RemedyDocument], 
                         output_dir: str) -> Dict[str, str]:
        """
        Save preprocessed data in multiple formats.
        
        Creates:
            - preprocessed_remedies.json (full data with metadata)
            - cleaned_text.txt (plain text for inspection)
            - remedies_summary.csv (summary table)
        
        Args:
            remedies: List of RemedyDocument objects
            output_dir: Directory to save files
            
        Returns:
            Dict mapping format name to file path
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        paths = {}
        
        # 1. JSON (full data)
        json_path = output_dir / "preprocessed_remedies.json"
        self.save(remedies, str(json_path))
        paths["json"] = str(json_path)
        
        # 2. Plain text (cleaned)
        txt_path = output_dir / "cleaned_text.txt"
        self.save_cleaned_text(remedies, str(txt_path))
        paths["txt"] = str(txt_path)
        
        # 3. CSV summary
        csv_path = output_dir / "remedies_summary.csv"
        self._save_summary_csv(remedies, str(csv_path))
        paths["csv"] = str(csv_path)
        
        print(f"\n📁 All formats saved to: {output_dir}")
        return paths
    
    def _save_summary_csv(self, remedies: List[RemedyDocument], output_path: str) -> None:
        """Save a CSV summary of all remedies."""
        import csv
        
        output_path = Path(output_path)
        
        with open(output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "id", "name", "synonyms", "text_length", 
                "token_count", "section_count", "sections"
            ])
            
            for r in remedies:
                writer.writerow([
                    r.id,
                    r.name,
                    "; ".join(r.synonyms),
                    len(r.text),
                    len(r.tokens),
                    len(r.sections),
                    ", ".join(r.sections.keys())
                ])
        
        print(f"📊 Saved summary CSV to: {output_path}")


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def validate_remedy(remedy: RemedyDocument) -> List[str]:
    """
    Validate a remedy document and return any issues found.
    
    Args:
        remedy: RemedyDocument to validate
        
    Returns:
        List of validation issue messages (empty if valid)
    """
    issues = []
    
    if not remedy.id:
        issues.append("Missing ID")
    
    if not remedy.name:
        issues.append("Missing name")
    
    if not remedy.text:
        issues.append("Missing text content")
    
    if len(remedy.text) < 50:
        issues.append(f"Very short text ({len(remedy.text)} chars)")
    
    if not remedy.sections:
        issues.append("No sections extracted")
    
    return issues


def print_remedy_summary(remedy: RemedyDocument) -> None:
    """Print a summary of a remedy document."""
    print(f"\n{'='*50}")
    print(f"📋 {remedy.name}")
    print(f"{'='*50}")
    print(f"ID: {remedy.id}")
    print(f"Synonyms: {', '.join(remedy.synonyms) if remedy.synonyms else 'None'}")
    print(f"Text length: {len(remedy.text)} chars")
    print(f"Sections: {', '.join(remedy.sections.keys()) if remedy.sections else 'None'}")
    print(f"Tokens: {len(remedy.tokens)}")
    print(f"\nFirst 200 chars:")
    print(f"  {remedy.text[:200]}...")


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    # Test with sample text
    sample_text = """
ABIES CANADENSIS
Pinus canadensis
Hemlock Spruce
Mucous membranes are affected by Abies can and gastric symptoms are most marked.
Head.––Feels light-headed, tipsy. Irritable.
Stomach.––Canine hunger with torpid liver. Gnawing, hungry, faint feeling.
Dose.––First to third potency.

ABIES NIGRA
Black Spruce
A powerful and long-acting remedy in various forms of disease.
Head.––Hot, with flushed cheeks. Low-spirited.
Stomach.––Pain in stomach always comes on after eating.
Modalities.––Worse after eating.
Dose.––First to thirtieth potency.
"""
    
    import tempfile
    import os
    
    # Create temp directory for demo
    temp_dir = tempfile.mkdtemp()
    output_path = os.path.join(temp_dir, "preprocessed_remedies.json")
    
    print("=" * 60)
    print("DEMO: Full Preprocessing Pipeline with Save/Load")
    print("=" * 60)
    
    # Run preprocessing and save
    preprocessor = TextPreprocessor()
    remedies = preprocessor.process_and_save(sample_text, output_path)
    
    # Print results
    for remedy in remedies:
        print_remedy_summary(remedy)
        
        # Validate
        issues = validate_remedy(remedy)
        if issues:
            print(f"\n⚠️ Validation issues: {issues}")
    
    print("\n" + "=" * 60)
    print("DEMO: Loading from saved file")
    print("=" * 60)
    
    # Load from file
    loaded_remedies, metadata = TextPreprocessor.load(output_path)
    print(f"\nMetadata: {metadata}")
    print(f"Loaded {len(loaded_remedies)} remedies successfully!")
    
    # Cleanup
    os.remove(output_path)
    os.rmdir(temp_dir)