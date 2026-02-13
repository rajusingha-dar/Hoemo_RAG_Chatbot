"""
Recursive Chunking Module for HomeoRAG

This module implements recursive character text splitting for remedy documents,
optimized for RAG retrieval with configurable chunk sizes and overlap.

Key Features:
    - Recursive splitting (paragraphs → sentences → words)
    - Preserves remedy and section metadata
    - Configurable chunk size and overlap
    - Multiple output formats (JSON, TXT, CSV)

Author: HomeoRAG Team
"""

import re
import json
import csv
import hashlib
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field, asdict


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class Chunk:
    """
    Represents a single chunk of text from a remedy.
    
    Attributes:
        chunk_id: Unique identifier for the chunk
        remedy_id: ID of the source remedy
        remedy_name: Name of the source remedy
        section: Section name (HEAD, STOMACH, etc.) or "GENERAL"
        text: The actual chunk text
        char_count: Number of characters
        word_count: Number of words
        chunk_index: Index within the remedy (0, 1, 2...)
        total_chunks: Total chunks for this remedy
        start_char: Starting character position in original text
        end_char: Ending character position in original text
        metadata: Additional metadata dict
    """
    chunk_id: str
    remedy_id: str
    remedy_name: str
    section: str
    text: str
    char_count: int
    word_count: int
    chunk_index: int
    total_chunks: int = 0
    start_char: int = 0
    end_char: int = 0
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return asdict(self)


# =============================================================================
# RECURSIVE TEXT SPLITTER
# =============================================================================

class RecursiveTextSplitter:
    """
    Recursively splits text into chunks using a hierarchy of separators.
    
    Splitting hierarchy:
        1. Double newlines (paragraphs)
        2. Single newlines
        3. Sentences (. ! ?)
        4. Commas and semicolons
        5. Spaces (words)
        6. Characters (last resort)
    """
    
    # Default separators in order of preference
    DEFAULT_SEPARATORS = [
        "\n\n",      # Paragraphs
        "\n",        # Lines
        ". ",        # Sentences (with space to avoid decimals)
        "! ",        # Exclamations
        "? ",        # Questions
        "; ",        # Semicolons
        ", ",        # Commas
        " ",         # Words
        "",          # Characters (last resort)
    ]
    
    def __init__(self, 
                 chunk_size: int = 512,
                 chunk_overlap: int = 50,
                 separators: Optional[List[str]] = None,
                 length_function: Optional[callable] = None):
        """
        Initialize the recursive text splitter.
        
        Args:
            chunk_size: Target size for each chunk (in characters)
            chunk_overlap: Number of overlapping characters between chunks
            separators: List of separators in order of preference
            length_function: Function to measure text length (default: len)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS
        self.length_function = length_function or len
    
    def split_text(self, text: str) -> List[str]:
        """
        Split text into chunks recursively.
        
        Args:
            text: Text to split
            
        Returns:
            List of text chunks
        """
        return self._split_text_recursive(text, self.separators)
    
    def _split_text_recursive(self, text: str, separators: List[str]) -> List[str]:
        """
        Recursively split text using the separator hierarchy.
        """
        final_chunks = []
        
        # Find the appropriate separator
        separator = separators[-1]  # Default to last (finest) separator
        new_separators = []
        
        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                new_separators = []
                break
            if sep in text:
                separator = sep
                new_separators = separators[i + 1:]
                break
        
        # Split by the chosen separator
        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)  # Character-level split
        
        # Process splits
        current_chunk = []
        current_length = 0
        
        for split in splits:
            split_length = self.length_function(split)
            
            # If single split is too large, recursively split it
            if split_length > self.chunk_size:
                # First, save any accumulated chunks
                if current_chunk:
                    merged = self._merge_splits(current_chunk, separator)
                    final_chunks.append(merged)
                    current_chunk = []
                    current_length = 0
                
                # Recursively split the large piece
                if new_separators:
                    sub_chunks = self._split_text_recursive(split, new_separators)
                    final_chunks.extend(sub_chunks)
                else:
                    # Can't split further, add as-is
                    final_chunks.append(split)
                continue
            
            # Check if adding this split would exceed chunk size
            separator_length = self.length_function(separator) if separator else 0
            potential_length = current_length + split_length
            if current_chunk:
                potential_length += separator_length
            
            if potential_length > self.chunk_size:
                # Save current chunk
                if current_chunk:
                    merged = self._merge_splits(current_chunk, separator)
                    final_chunks.append(merged)
                
                # Start new chunk with overlap
                current_chunk = self._get_overlap_splits(current_chunk, separator)
                current_length = sum(self.length_function(s) for s in current_chunk)
                if current_chunk:
                    current_length += separator_length * (len(current_chunk) - 1)
            
            current_chunk.append(split)
            current_length = sum(self.length_function(s) for s in current_chunk)
            if len(current_chunk) > 1:
                current_length += separator_length * (len(current_chunk) - 1)
        
        # Don't forget the last chunk
        if current_chunk:
            merged = self._merge_splits(current_chunk, separator)
            final_chunks.append(merged)
        
        return final_chunks
    
    def _merge_splits(self, splits: List[str], separator: str) -> str:
        """Merge splits back together with the separator."""
        return separator.join(splits)
    
    def _get_overlap_splits(self, splits: List[str], separator: str) -> List[str]:
        """Get splits for overlap from the end of current chunk."""
        if not splits or self.chunk_overlap <= 0:
            return []
        
        # Calculate how many splits to keep for overlap
        overlap_splits = []
        overlap_length = 0
        separator_length = self.length_function(separator) if separator else 0
        
        for split in reversed(splits):
            split_length = self.length_function(split)
            if overlap_length + split_length > self.chunk_overlap:
                break
            overlap_splits.insert(0, split)
            overlap_length += split_length + separator_length
        
        return overlap_splits


# =============================================================================
# REMEDY CHUNKER
# =============================================================================

class RemedyChunker:
    """
    Chunks remedy documents with metadata preservation.
    
    Features:
        - Maintains remedy and section context
        - Generates unique chunk IDs
        - Tracks chunk positions
        - Supports multiple chunking strategies
    """
    
    def __init__(self,
                 chunk_size: int = 512,
                 chunk_overlap: int = 50,
                 min_chunk_size: int = 50,
                 include_remedy_name: bool = True,
                 include_section_header: bool = True):
        """
        Initialize the remedy chunker.
        
        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks
            min_chunk_size: Minimum chunk size (smaller chunks are merged)
            include_remedy_name: Add remedy name to chunk text
            include_section_header: Add section name to chunk text
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.include_remedy_name = include_remedy_name
        self.include_section_header = include_section_header
        
        self.splitter = RecursiveTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    
    def chunk_remedy(self, remedy: Dict) -> List[Chunk]:
        """
        Chunk a single remedy document.
        
        Args:
            remedy: Remedy dict with id, name, text, sections
            
        Returns:
            List of Chunk objects
        """
        remedy_id = remedy.get("id", "unknown")
        remedy_name = remedy.get("name", "Unknown")
        text = remedy.get("text", "")
        sections = remedy.get("sections", {})
        
        chunks = []
        chunk_index = 0
        
        # Strategy 1: Chunk by sections if available
        if sections:
            # First, chunk any text before sections (intro text)
            intro_text = self._extract_intro_text(text, sections)
            if intro_text and len(intro_text.strip()) >= self.min_chunk_size:
                intro_chunks = self._chunk_text_with_metadata(
                    text=intro_text,
                    remedy_id=remedy_id,
                    remedy_name=remedy_name,
                    section="INTRODUCTION",
                    start_index=chunk_index
                )
                chunks.extend(intro_chunks)
                chunk_index += len(intro_chunks)
            
            # Then chunk each section
            for section_name, section_text in sections.items():
                if not section_text or len(section_text.strip()) < self.min_chunk_size:
                    continue
                
                section_chunks = self._chunk_text_with_metadata(
                    text=section_text,
                    remedy_id=remedy_id,
                    remedy_name=remedy_name,
                    section=section_name,
                    start_index=chunk_index
                )
                chunks.extend(section_chunks)
                chunk_index += len(section_chunks)
        else:
            # Strategy 2: Chunk entire text if no sections
            chunks = self._chunk_text_with_metadata(
                text=text,
                remedy_id=remedy_id,
                remedy_name=remedy_name,
                section="GENERAL",
                start_index=0
            )
        
        # Update total_chunks for all chunks
        total = len(chunks)
        for chunk in chunks:
            chunk.total_chunks = total
        
        return chunks
    
    def _extract_intro_text(self, full_text: str, sections: Dict) -> str:
        """Extract text that appears before any section."""
        if not sections:
            return ""
        
        # Find the earliest section position
        first_section_pos = len(full_text)
        for section_name in sections.keys():
            pattern = rf"\b{section_name}\s*:"
            match = re.search(pattern, full_text, re.IGNORECASE)
            if match and match.start() < first_section_pos:
                first_section_pos = match.start()
        
        return full_text[:first_section_pos].strip()
    
    def _chunk_text_with_metadata(self,
                                   text: str,
                                   remedy_id: str,
                                   remedy_name: str,
                                   section: str,
                                   start_index: int) -> List[Chunk]:
        """
        Chunk text and attach metadata.
        """
        # Split text into chunks
        text_chunks = self.splitter.split_text(text)
        
        # Filter out tiny chunks
        text_chunks = [c for c in text_chunks if len(c.strip()) >= self.min_chunk_size]
        
        # Merge very small final chunk with previous
        if len(text_chunks) > 1 and len(text_chunks[-1]) < self.min_chunk_size:
            text_chunks[-2] = text_chunks[-2] + " " + text_chunks[-1]
            text_chunks = text_chunks[:-1]
        
        chunks = []
        current_pos = 0
        
        for i, chunk_text in enumerate(text_chunks):
            # Find position in original text
            start_char = text.find(chunk_text[:50], current_pos)
            if start_char == -1:
                start_char = current_pos
            end_char = start_char + len(chunk_text)
            current_pos = start_char + 1
            
            # Build final chunk text with optional headers
            final_text = self._build_chunk_text(chunk_text, remedy_name, section)
            
            # Generate unique chunk ID
            chunk_id = self._generate_chunk_id(remedy_id, section, i)
            
            chunk = Chunk(
                chunk_id=chunk_id,
                remedy_id=remedy_id,
                remedy_name=remedy_name,
                section=section,
                text=final_text,
                char_count=len(final_text),
                word_count=len(final_text.split()),
                chunk_index=start_index + i,
                start_char=start_char,
                end_char=end_char,
                metadata={
                    "original_text": chunk_text,
                    "has_header": self.include_remedy_name or self.include_section_header
                }
            )
            chunks.append(chunk)
        
        return chunks
    
    def _build_chunk_text(self, text: str, remedy_name: str, section: str) -> str:
        """Build final chunk text with optional headers."""
        parts = []
        
        if self.include_remedy_name:
            parts.append(f"[{remedy_name}]")
        
        if self.include_section_header and section != "GENERAL":
            parts.append(f"[{section}]")
        
        if parts:
            header = " ".join(parts)
            return f"{header}\n{text}"
        
        return text
    
    def _generate_chunk_id(self, remedy_id: str, section: str, index: int) -> str:
        """Generate a unique chunk ID."""
        raw = f"{remedy_id}_{section}_{index}"
        # Create short hash for uniqueness
        hash_suffix = hashlib.md5(raw.encode()).hexdigest()[:6]
        return f"{remedy_id}_{section.lower()}_{index}_{hash_suffix}"
    
    def chunk_all_remedies(self, remedies: List[Dict]) -> List[Chunk]:
        """
        Chunk all remedies.
        
        Args:
            remedies: List of remedy dictionaries
            
        Returns:
            List of all Chunk objects
        """
        all_chunks = []
        
        print(f"📦 Chunking {len(remedies)} remedies...")
        
        for i, remedy in enumerate(remedies):
            chunks = self.chunk_remedy(remedy)
            all_chunks.extend(chunks)
            
            if (i + 1) % 100 == 0:
                print(f"   Processed {i + 1}/{len(remedies)} remedies...")
        
        print(f"✅ Created {len(all_chunks)} chunks from {len(remedies)} remedies")
        return all_chunks


# =============================================================================
# CHUNK STORAGE
# =============================================================================

class ChunkStorage:
    """
    Handles saving and loading chunks in multiple formats.
    """
    
    @staticmethod
    def save_json(chunks: List[Chunk], output_path: str, 
                  include_metadata: bool = True) -> str:
        """
        Save chunks to JSON file.
        
        Args:
            chunks: List of Chunk objects
            output_path: Path to save JSON
            include_metadata: Include processing metadata
            
        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Build output data
        output_data = {
            "metadata": {
                "created_at": datetime.now().isoformat(),
                "total_chunks": len(chunks),
                "unique_remedies": len(set(c.remedy_id for c in chunks)),
                "chunking_version": "1.0.0"
            },
            "chunks": [c.to_dict() for c in chunks]
        }
        
        # Calculate stats
        output_data["metadata"]["stats"] = {
            "avg_chunk_size": sum(c.char_count for c in chunks) / len(chunks) if chunks else 0,
            "avg_word_count": sum(c.word_count for c in chunks) / len(chunks) if chunks else 0,
            "min_chunk_size": min(c.char_count for c in chunks) if chunks else 0,
            "max_chunk_size": max(c.char_count for c in chunks) if chunks else 0,
        }
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Saved {len(chunks)} chunks to: {output_path}")
        return str(output_path)
    
    @staticmethod
    def save_txt(chunks: List[Chunk], output_path: str) -> str:
        """
        Save chunks to readable text file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"# HomeoRAG Chunks\n")
            f.write(f"# Generated: {datetime.now().isoformat()}\n")
            f.write(f"# Total Chunks: {len(chunks)}\n")
            f.write("=" * 70 + "\n\n")
            
            current_remedy = None
            for chunk in chunks:
                # Add remedy separator
                if chunk.remedy_id != current_remedy:
                    if current_remedy is not None:
                        f.write("\n" + "=" * 70 + "\n\n")
                    current_remedy = chunk.remedy_id
                    f.write(f"REMEDY: {chunk.remedy_name}\n")
                    f.write(f"ID: {chunk.remedy_id}\n")
                    f.write("-" * 70 + "\n\n")
                
                # Write chunk
                f.write(f"[Chunk {chunk.chunk_index + 1}/{chunk.total_chunks}]")
                f.write(f" Section: {chunk.section}")
                f.write(f" | {chunk.char_count} chars | {chunk.word_count} words\n")
                f.write("-" * 40 + "\n")
                f.write(chunk.text)
                f.write("\n\n")
        
        print(f"📄 Saved chunks text to: {output_path}")
        return str(output_path)
    
    @staticmethod
    def save_csv(chunks: List[Chunk], output_path: str) -> str:
        """
        Save chunks summary to CSV.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "chunk_id", "remedy_id", "remedy_name", "section",
                "chunk_index", "total_chunks", "char_count", "word_count",
                "text_preview"
            ])
            
            for chunk in chunks:
                # Truncate text for preview
                preview = chunk.text[:100].replace("\n", " ")
                if len(chunk.text) > 100:
                    preview += "..."
                
                writer.writerow([
                    chunk.chunk_id,
                    chunk.remedy_id,
                    chunk.remedy_name,
                    chunk.section,
                    chunk.chunk_index,
                    chunk.total_chunks,
                    chunk.char_count,
                    chunk.word_count,
                    preview
                ])
        
        print(f"📊 Saved chunks CSV to: {output_path}")
        return str(output_path)
    
    @staticmethod
    def load_json(input_path: str) -> Tuple[List[Chunk], Dict]:
        """
        Load chunks from JSON file.
        
        Returns:
            Tuple of (List of Chunk objects, metadata dict)
        """
        input_path = Path(input_path)
        
        if not input_path.exists():
            raise FileNotFoundError(f"Chunks file not found: {input_path}")
        
        print(f"📂 Loading chunks from: {input_path}")
        
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        metadata = data.get("metadata", {})
        chunks_data = data.get("chunks", [])
        
        # Convert dicts back to Chunk objects
        chunks = []
        for c in chunks_data:
            chunk = Chunk(
                chunk_id=c["chunk_id"],
                remedy_id=c["remedy_id"],
                remedy_name=c["remedy_name"],
                section=c["section"],
                text=c["text"],
                char_count=c["char_count"],
                word_count=c["word_count"],
                chunk_index=c["chunk_index"],
                total_chunks=c.get("total_chunks", 0),
                start_char=c.get("start_char", 0),
                end_char=c.get("end_char", 0),
                metadata=c.get("metadata", {})
            )
            chunks.append(chunk)
        
        print(f"✅ Loaded {len(chunks)} chunks")
        return chunks, metadata


# =============================================================================
# MAIN CHUNKING PIPELINE
# =============================================================================

class ChunkingPipeline:
    """
    Main chunking pipeline that integrates with the ingestion pipeline.
    """
    
    def __init__(self,
                 chunk_size: int = 512,
                 chunk_overlap: int = 50,
                 min_chunk_size: int = 50,
                 include_remedy_name: bool = True,
                 include_section_header: bool = True,
                 output_dir: Optional[Path] = None):
        """
        Initialize the chunking pipeline.
        """
        self.chunker = RemedyChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_size=min_chunk_size,
            include_remedy_name=include_remedy_name,
            include_section_header=include_section_header
        )
        self.output_dir = output_dir or Path("data")
        
        # Store settings for metadata
        self.settings = {
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "min_chunk_size": min_chunk_size,
            "include_remedy_name": include_remedy_name,
            "include_section_header": include_section_header
        }
    
    def run(self, remedies: List[Dict], 
            save_outputs: bool = True) -> List[Chunk]:
        """
        Run the chunking pipeline.
        
        Args:
            remedies: List of remedy dictionaries
            save_outputs: Whether to save output files
            
        Returns:
            List of Chunk objects
        """
        print("\n" + "=" * 60)
        print("📦 Starting Chunking Pipeline")
        print("=" * 60)
        print(f"   Chunk size: {self.settings['chunk_size']} chars")
        print(f"   Overlap: {self.settings['chunk_overlap']} chars")
        print(f"   Min chunk: {self.settings['min_chunk_size']} chars")
        print()
        
        # Chunk all remedies
        chunks = self.chunker.chunk_all_remedies(remedies)
        
        # Save outputs
        if save_outputs:
            self._save_all_outputs(chunks)
        
        # Print summary
        self._print_summary(chunks)
        
        return chunks
    
    def _save_all_outputs(self, chunks: List[Chunk]) -> Dict[str, str]:
        """Save chunks in all formats."""
        print("\n💾 Saving chunk outputs...")
        
        paths = {}
        
        # JSON (primary format)
        paths["json"] = ChunkStorage.save_json(
            chunks, 
            self.output_dir / "chunks.json"
        )
        
        # Text (for inspection)
        paths["txt"] = ChunkStorage.save_txt(
            chunks,
            self.output_dir / "chunks_readable.txt"
        )
        
        # CSV (for analysis)
        paths["csv"] = ChunkStorage.save_csv(
            chunks,
            self.output_dir / "chunks_summary.csv"
        )
        
        return paths
    
    def _print_summary(self, chunks: List[Chunk]) -> None:
        """Print chunking summary statistics."""
        print("\n" + "=" * 60)
        print("📊 Chunking Summary")
        print("=" * 60)
        
        total_chunks = len(chunks)
        unique_remedies = len(set(c.remedy_id for c in chunks))
        
        char_counts = [c.char_count for c in chunks]
        word_counts = [c.word_count for c in chunks]
        
        print(f"Total chunks: {total_chunks}")
        print(f"Unique remedies: {unique_remedies}")
        print(f"Avg chunks per remedy: {total_chunks / unique_remedies:.1f}")
        print()
        print(f"Chunk size (chars):")
        print(f"   Min: {min(char_counts)}")
        print(f"   Max: {max(char_counts)}")
        print(f"   Avg: {sum(char_counts) / len(char_counts):.0f}")
        print()
        print(f"Chunk size (words):")
        print(f"   Min: {min(word_counts)}")
        print(f"   Max: {max(word_counts)}")
        print(f"   Avg: {sum(word_counts) / len(word_counts):.0f}")
        
        # Section distribution
        sections = {}
        for c in chunks:
            sections[c.section] = sections.get(c.section, 0) + 1
        
        print()
        print("Chunks by section:")
        for section, count in sorted(sections.items(), key=lambda x: -x[1])[:10]:
            print(f"   {section}: {count}")
    
    @staticmethod
    def load_chunks(input_path: str) -> Tuple[List[Chunk], Dict]:
        """Load chunks from saved JSON file."""
        return ChunkStorage.load_json(input_path)


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    # Test with sample remedy
    sample_remedies = [
        {
            "id": "abies_canadensis",
            "name": "ABIES CANADENSIS",
            "text": """Mucous membranes are affected by Abies can and gastric symptoms are most marked, and a catarrhal condition of the stomach is produced. There are peculiar cravings and chilly sensations that are very characteristic, especially for women with uterine displacement.

HEAD: Feels light-headed, tipsy. Irritable. Swimming sensation.

STOMACH: Canine hunger with torpid liver. Gnawing, hungry, faint feeling at the epigastrium. Great appetite, craving for meat, pickles, radishes, turnips, artichokes, coarse food. Tendency to eat far beyond capacity for digestion. Burning and distention of stomach.

FEMALE: Uterine displacements. Sore feeling at fundus of uterus, relieved by pressure. Prostration; wants to lie down all the time.

DOSE: First to third potency.""",
            "sections": {
                "HEAD": "Feels light-headed, tipsy. Irritable. Swimming sensation.",
                "STOMACH": "Canine hunger with torpid liver. Gnawing, hungry, faint feeling at the epigastrium. Great appetite, craving for meat, pickles, radishes, turnips, artichokes, coarse food. Tendency to eat far beyond capacity for digestion. Burning and distention of stomach.",
                "FEMALE": "Uterine displacements. Sore feeling at fundus of uterus, relieved by pressure. Prostration; wants to lie down all the time.",
                "DOSE": "First to third potency."
            }
        }
    ]
    
    # Run pipeline
    pipeline = ChunkingPipeline(
        chunk_size=300,
        chunk_overlap=50,
        min_chunk_size=50,
        output_dir=Path("data")
    )
    
    chunks = pipeline.run(sample_remedies, save_outputs=False)
    
    # Print sample chunks
    print("\n" + "=" * 60)
    print("📋 Sample Chunks:")
    print("=" * 60)
    for chunk in chunks[:3]:
        print(f"\n[{chunk.chunk_id}]")
        print(f"Section: {chunk.section}")
        print(f"Size: {chunk.char_count} chars, {chunk.word_count} words")
        print("-" * 40)
        print(chunk.text)