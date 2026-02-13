"""
Ingestion Pipeline for HomeoRAG

This pipeline orchestrates the complete data processing flow:
    1. Load raw data
    2. Preprocess and clean text
    3. Chunk documents for RAG
    4. Cache all outputs for reuse

Usage:
    # Full pipeline (preprocess + chunk)
    pipeline = IngestionPipeline()
    remedies, chunks = pipeline.run()
    
    # Load from cache (fast)
    remedies, chunks = pipeline.run()  # Automatically loads if cached
    
    # Force reprocessing
    remedies, chunks = pipeline.run(force_reprocess=True)

Author: HomeoRAG Team
"""

from pathlib import Path
from typing import List, Optional, Tuple, Dict
import json

from src.loader.data_loader import DataLoader
from src.preprocessing.text_preprocessing import TextPreprocessor, RemedyDocument
from src.chunking.recursive_chunker import ChunkingPipeline, Chunk, ChunkStorage
from src.config import DATA_PATH, PROCESSED_OUTPUT_PATH


class IngestionPipeline:
    """
    Main ingestion pipeline with preprocessing and chunking.
    
    Workflow:
        1. Check if preprocessed cache exists
        2. If yes → Load from cache
        3. If no → Load raw data → Preprocess → Save cache
        4. Check if chunks cache exists
        5. If yes → Load from cache
        6. If no → Chunk remedies → Save cache
    """
    
    def __init__(self, 
                 data_path: Optional[Path] = None,
                 cache_dir: Optional[Path] = None,
                 chunk_size: int = 512,
                 chunk_overlap: int = 50,
                 min_chunk_size: int = 50):
        """
        Initialize the ingestion pipeline.
        
        Args:
            data_path: Path to raw data file
            cache_dir: Directory for cached outputs
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks
            min_chunk_size: Minimum chunk size
        """
        self.data_path = data_path or DATA_PATH
        self.cache_dir = cache_dir or self.data_path.parent
        
        # Cache paths
        self.preprocessed_cache = self.cache_dir / "preprocessed_remedies.json"
        self.chunks_cache = self.cache_dir / "chunks.json"
        
        # Initialize components
        self.loader = DataLoader()
        self.preprocessor = TextPreprocessor(
            normalize_ligatures=True,
            standardize_headers=True,
            generate_tokens=True
        )
        
        # Chunking settings
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
    
    def run(self, 
            force_reprocess: bool = False,
            force_rechunk: bool = False) -> Tuple[List[RemedyDocument], List[Chunk]]:
        """
        Run the full ingestion pipeline.
        
        Args:
            force_reprocess: If True, ignore preprocessing cache
            force_rechunk: If True, ignore chunking cache
            
        Returns:
            Tuple of (List of RemedyDocument, List of Chunk)
        """
        print("\n" + "=" * 60)
        print("🚀 Starting HomeoRAG Ingestion Pipeline")
        print("=" * 60)
        
        # ==========================
        # PHASE 1: PREPROCESSING
        # ==========================
        remedies = self._run_preprocessing(force_reprocess)
        
        # ==========================
        # PHASE 2: CHUNKING
        # ==========================
        chunks = self._run_chunking(remedies, force_rechunk or force_reprocess)
        
        # ==========================
        # DONE
        # ==========================
        print("\n" + "=" * 60)
        print("🎉 Ingestion Pipeline Complete!")
        print(f"   Remedies: {len(remedies)}")
        print(f"   Chunks: {len(chunks)}")
        print("=" * 60 + "\n")
        
        return remedies, chunks
    
    def run_preprocessing_only(self, force: bool = False) -> List[RemedyDocument]:
        """Run only the preprocessing phase."""
        print("\n" + "=" * 60)
        print("🚀 Running Preprocessing Only")
        print("=" * 60)
        return self._run_preprocessing(force)
    
    def run_chunking_only(self, 
                          remedies: Optional[List[RemedyDocument]] = None,
                          force: bool = False) -> List[Chunk]:
        """Run only the chunking phase."""
        print("\n" + "=" * 60)
        print("🚀 Running Chunking Only")
        print("=" * 60)
        
        # Load remedies if not provided
        if remedies is None:
            remedies = self._run_preprocessing(force=False)
        
        return self._run_chunking(remedies, force)
    
    # =========================================================================
    # PREPROCESSING
    # =========================================================================
    
    def _run_preprocessing(self, force: bool = False) -> List[RemedyDocument]:
        """Run the preprocessing phase."""
        
        # Try loading from cache
        if not force:
            remedies = self._try_load_preprocessed_cache()
            if remedies is not None:
                return remedies
        else:
            print("\n⚠️ Force reprocess enabled - ignoring preprocessing cache")
        
        # Load and process raw data
        print("\n" + "-" * 40)
        print("📂 Step 1: Loading Raw Data")
        print("-" * 40)
        raw_text = self.loader.load()
        print(f"   Loaded {len(raw_text):,} characters")
        
        # Preprocess
        print("\n" + "-" * 40)
        print("🔄 Step 2: Preprocessing")
        print("-" * 40)
        remedies = self.preprocessor.process(raw_text)
        
        # Save cache
        print("\n" + "-" * 40)
        print("💾 Step 3: Saving Preprocessing Cache")
        print("-" * 40)
        self._save_preprocessed_cache(remedies)
        
        return remedies
    
    def _try_load_preprocessed_cache(self) -> Optional[List[RemedyDocument]]:
        """Try to load preprocessed data from cache."""
        print("\n" + "-" * 40)
        print("🔍 Checking for preprocessed cache...")
        print("-" * 40)
        
        if not self.preprocessed_cache.exists():
            print(f"   ❌ Cache not found: {self.preprocessed_cache}")
            return None
        
        # Check if raw data is newer
        if self.data_path.exists():
            if self.data_path.stat().st_mtime > self.preprocessed_cache.stat().st_mtime:
                print("   ⚠️ Raw data is newer - reprocessing")
                return None
        
        try:
            remedies, metadata = TextPreprocessor.load(str(self.preprocessed_cache))
            print(f"   ✅ Loaded from cache!")
            print(f"   📅 Created: {metadata.get('created_at', 'Unknown')}")
            print(f"   📊 Remedies: {len(remedies)}")
            return remedies
        except Exception as e:
            print(f"   ❌ Error loading cache: {e}")
            return None
    
    def _save_preprocessed_cache(self, remedies: List[RemedyDocument]) -> None:
        """Save preprocessed data to cache."""
        try:
            # Save JSON (primary)
            self.preprocessor.save(remedies, str(self.preprocessed_cache))
            
            # Save text version
            txt_path = self.preprocessed_cache.with_name("cleaned_text.txt")
            self.preprocessor.save_cleaned_text(remedies, str(txt_path))
            
            # Save CSV summary
            csv_path = self.preprocessed_cache.with_name("remedies_summary.csv")
            self.preprocessor._save_summary_csv(remedies, str(csv_path))
            
        except Exception as e:
            print(f"   ⚠️ Warning: Could not save cache: {e}")
    
    # =========================================================================
    # CHUNKING
    # =========================================================================
    
    def _run_chunking(self, remedies: List[RemedyDocument], force: bool = False) -> List[Chunk]:
        """Run the chunking phase."""
        
        # Try loading from cache
        if not force:
            chunks = self._try_load_chunks_cache()
            if chunks is not None:
                return chunks
        else:
            print("\n⚠️ Force rechunk enabled - ignoring chunks cache")
        
        # Chunk remedies
        print("\n" + "-" * 40)
        print("📦 Step 4: Chunking Remedies")
        print("-" * 40)
        
        # Convert RemedyDocument to dict for chunking
        remedies_dict = [r.to_dict() for r in remedies]
        
        # Create chunking pipeline
        chunking_pipeline = ChunkingPipeline(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            min_chunk_size=self.min_chunk_size,
            include_remedy_name=True,
            include_section_header=True,
            output_dir=self.cache_dir
        )
        
        # Run chunking
        chunks = chunking_pipeline.run(remedies_dict, save_outputs=True)
        
        return chunks
    
    def _try_load_chunks_cache(self) -> Optional[List[Chunk]]:
        """Try to load chunks from cache."""
        print("\n" + "-" * 40)
        print("🔍 Checking for chunks cache...")
        print("-" * 40)
        
        if not self.chunks_cache.exists():
            print(f"   ❌ Cache not found: {self.chunks_cache}")
            return None
        
        # Check if preprocessed data is newer
        if self.preprocessed_cache.exists():
            if self.preprocessed_cache.stat().st_mtime > self.chunks_cache.stat().st_mtime:
                print("   ⚠️ Preprocessed data is newer - rechunking")
                return None
        
        try:
            chunks, metadata = ChunkStorage.load_json(str(self.chunks_cache))
            print(f"   ✅ Loaded from cache!")
            print(f"   📅 Created: {metadata.get('created_at', 'Unknown')}")
            print(f"   📊 Chunks: {len(chunks)}")
            return chunks
        except Exception as e:
            print(f"   ❌ Error loading cache: {e}")
            return None
    
    # =========================================================================
    # UTILITY METHODS
    # =========================================================================
    
    def get_remedy_by_id(self, remedy_id: str) -> Optional[RemedyDocument]:
        """Get a specific remedy by ID."""
        remedies, _ = self.run()
        for remedy in remedies:
            if remedy.id == remedy_id:
                return remedy
        return None
    
    def get_chunks_by_remedy(self, remedy_id: str) -> List[Chunk]:
        """Get all chunks for a specific remedy."""
        _, chunks = self.run()
        return [c for c in chunks if c.remedy_id == remedy_id]
    
    def search_chunks(self, query: str) -> List[Chunk]:
        """Simple text search across chunks."""
        _, chunks = self.run()
        query_lower = query.lower()
        return [c for c in chunks if query_lower in c.text.lower()]
    
    def get_stats(self) -> Dict:
        """Get pipeline statistics."""
        remedies, chunks = self.run()
        
        return {
            "total_remedies": len(remedies),
            "total_chunks": len(chunks),
            "avg_chunks_per_remedy": len(chunks) / len(remedies) if remedies else 0,
            "avg_chunk_size": sum(c.char_count for c in chunks) / len(chunks) if chunks else 0,
            "chunk_settings": {
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "min_chunk_size": self.min_chunk_size
            }
        }


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Demo the pipeline
    pipeline = IngestionPipeline(
        chunk_size=512,
        chunk_overlap=50,
        min_chunk_size=50
    )
    
    # Run full pipeline
    remedies, chunks = pipeline.run()
    
    # Print sample
    print("\n" + "=" * 60)
    print("🔬 Sample Chunk:")
    print("=" * 60)
    if chunks:
        sample = chunks[0]
        print(f"Chunk ID: {sample.chunk_id}")
        print(f"Remedy: {sample.remedy_name}")
        print(f"Section: {sample.section}")
        print(f"Size: {sample.char_count} chars, {sample.word_count} words")
        print("-" * 40)
        print(sample.text[:500])





# """
# Ingestion Pipeline for HomeoRAG

# This pipeline orchestrates the data loading, preprocessing, and caching
# for the Boericke Materia Medica dataset.

# Usage:
#     # First run - processes and saves
#     pipeline = IngestionPipeline()
#     remedies = pipeline.run()
    
#     # Subsequent runs - loads from cache
#     pipeline = IngestionPipeline()
#     remedies = pipeline.run()  # Automatically loads from cache
    
#     # Force reprocessing
#     remedies = pipeline.run(force_reprocess=True)

# Author: HomeoRAG Team
# """

# from pathlib import Path
# from typing import List, Optional

# from src.loader.data_loader import DataLoader
# from src.preprocessing.text_preprocessing import TextPreprocessor, RemedyDocument
# from src.config import DATA_PATH, PROCESSED_OUTPUT_PATH


# class IngestionPipeline:
#     """
#     Main ingestion pipeline with caching support.
    
#     Workflow:
#         1. Check if preprocessed cache exists
#         2. If yes → Load from cache (fast)
#         3. If no → Load raw data → Preprocess → Save cache
#     """
    
#     def __init__(self, 
#                  data_path: Optional[Path] = None,
#                  cache_path: Optional[Path] = None):
#         """
#         Initialize the ingestion pipeline.
        
#         Args:
#             data_path: Path to raw data file (default: from config)
#             cache_path: Path to preprocessed cache (default: from config)
#         """
#         self.data_path = data_path or DATA_PATH
#         self.cache_path = cache_path or PROCESSED_OUTPUT_PATH
        
#         # Ensure cache path has .json extension
#         if self.cache_path.suffix != '.json':
#             self.cache_path = self.cache_path.with_suffix('.json')
        
#         self.loader = DataLoader()
#         self.preprocessor = TextPreprocessor(
#             normalize_ligatures=True,
#             standardize_headers=True,
#             generate_tokens=True
#         )
    
#     def run(self, force_reprocess: bool = False) -> List[RemedyDocument]:
#         """
#         Run the ingestion pipeline.
        
#         Args:
#             force_reprocess: If True, ignore cache and reprocess
            
#         Returns:
#             List of RemedyDocument objects
#         """
#         print("\n" + "="*60)
#         print("🚀 Starting HomeoRAG Ingestion Pipeline")
#         print("="*60)
        
#         # ==========================
#         # STEP 1: CHECK CACHE
#         # ==========================
#         if not force_reprocess:
#             remedies = self._try_load_cache()
#             if remedies is not None:
#                 return remedies
#         else:
#             print("\n⚠️ Force reprocess enabled - ignoring cache")
        
#         # ==========================
#         # STEP 2: LOAD RAW DATA
#         # ==========================
#         print("\n" + "-"*40)
#         print("📂 Step 1: Loading Raw Data")
#         print("-"*40)
#         raw_text = self.loader.load()
#         print(f"   Loaded {len(raw_text):,} characters")
        
#         # ==========================
#         # STEP 3: PREPROCESS
#         # ==========================
#         print("\n" + "-"*40)
#         print("🔄 Step 2: Preprocessing")
#         print("-"*40)
#         remedies = self.preprocessor.process(raw_text)
        
#         # ==========================
#         # STEP 4: SAVE CACHE
#         # ==========================
#         print("\n" + "-"*40)
#         print("💾 Step 3: Saving Cache")
#         print("-"*40)
#         self._save_cache(remedies)
        
#         # ==========================
#         # DONE
#         # ==========================
#         print("\n" + "="*60)
#         print("🎉 Ingestion Pipeline Complete!")
#         print(f"   Total remedies: {len(remedies)}")
#         print(f"   Cache saved to: {self.cache_path}")
#         print("="*60 + "\n")
        
#         return remedies
    
#     def _try_load_cache(self) -> Optional[List[RemedyDocument]]:
#         """
#         Try to load from cache if it exists and is valid.
        
#         Returns:
#             List of RemedyDocument if cache loaded, None otherwise
#         """
#         print("\n" + "-"*40)
#         print("🔍 Checking for cached preprocessed data...")
#         print("-"*40)
        
#         if not self.cache_path.exists():
#             print(f"   ❌ Cache not found: {self.cache_path}")
#             return None
        
#         # Check if raw data is newer than cache
#         if self.data_path.exists():
#             raw_mtime = self.data_path.stat().st_mtime
#             cache_mtime = self.cache_path.stat().st_mtime
            
#             if raw_mtime > cache_mtime:
#                 print("   ⚠️ Raw data is newer than cache - reprocessing")
#                 return None
        
#         # Load from cache
#         try:
#             remedies, metadata = TextPreprocessor.load(str(self.cache_path))
#             print(f"   ✅ Loaded from cache!")
#             print(f"   📅 Created: {metadata.get('created_at', 'Unknown')}")
#             print(f"   📊 Remedies: {len(remedies)}")
#             return remedies
#         except Exception as e:
#             print(f"   ❌ Error loading cache: {e}")
#             return None
    
#     def _save_cache(self, remedies: List[RemedyDocument]) -> None:
#         """Save processed remedies to cache in multiple formats."""
#         try:
#             # Save JSON (primary cache)
#             self.preprocessor.save(remedies, str(self.cache_path))
            
#             # Also save plain text version for inspection
#             txt_path = self.cache_path.with_name("cleaned_text.txt")
#             self.preprocessor.save_cleaned_text(remedies, str(txt_path))
            
#             # Save CSV summary
#             csv_path = self.cache_path.with_name("remedies_summary.csv")
#             self.preprocessor._save_summary_csv(remedies, str(csv_path))
            
#         except Exception as e:
#             print(f"   ⚠️ Warning: Could not save cache: {e}")
    
#     def get_remedy_by_id(self, remedy_id: str) -> Optional[RemedyDocument]:
#         """
#         Get a specific remedy by ID.
        
#         Args:
#             remedy_id: The remedy ID (e.g., "abies_nigra")
            
#         Returns:
#             RemedyDocument if found, None otherwise
#         """
#         remedies = self.run()
#         for remedy in remedies:
#             if remedy.id == remedy_id:
#                 return remedy
#         return None
    
#     def get_remedy_by_name(self, name: str) -> Optional[RemedyDocument]:
#         """
#         Get a specific remedy by name (case-insensitive).
        
#         Args:
#             name: The remedy name (e.g., "ABIES NIGRA" or "abies nigra")
            
#         Returns:
#             RemedyDocument if found, None otherwise
#         """
#         remedies = self.run()
#         name_upper = name.upper()
#         for remedy in remedies:
#             if remedy.name == name_upper:
#                 return remedy
#         return None
    
#     def search_remedies(self, query: str) -> List[RemedyDocument]:
#         """
#         Simple search across remedy names and text.
        
#         Args:
#             query: Search query string
            
#         Returns:
#             List of matching RemedyDocument objects
#         """
#         remedies = self.run()
#         query_lower = query.lower()
        
#         results = []
#         for remedy in remedies:
#             if (query_lower in remedy.name.lower() or 
#                 query_lower in remedy.text_normalized or
#                 any(query_lower in syn.lower() for syn in remedy.synonyms)):
#                 results.append(remedy)
        
#         return results


# # =============================================================================
# # MAIN
# # =============================================================================

# if __name__ == "__main__":
#     # Demo the pipeline
#     pipeline = IngestionPipeline()
    
#     # First run
#     print("\n" + "🔵"*30)
#     print("FIRST RUN - Will process and cache")
#     print("🔵"*30)
#     remedies = pipeline.run()
    
#     # Second run - should load from cache
#     print("\n" + "🟢"*30)
#     print("SECOND RUN - Should load from cache")
#     print("🟢"*30)
#     remedies = pipeline.run()
    
#     # Demo search
#     print("\n" + "🔍"*30)
#     print("DEMO: Search for 'stomach'")
#     print("🔍"*30)
#     results = pipeline.search_remedies("stomach")
#     print(f"Found {len(results)} remedies mentioning 'stomach'")
#     for r in results[:3]:
#         print(f"  - {r.name}")