
import os
from pathlib import Path


PROJECT_STRUCTURE = {
    "src": {
        "__init__.py": "",
        "config.py": "",
        "main.py": "",
        "preprocessing": {
            "__init__.py": "",
            "cleaner.py": "",
            "remedy_parser.py": "",
        },
        "chunking": {
            "__init__.py": "",
            "recursive_chunker.py": "",
            "chunk_id.py": "",
        },
        "embeddings": {
            "__init__.py": "",
            "embedding_factory.py": "",
        },
        "vectorstore": {
            "__init__.py": "",
            "faiss_store.py": "",
        },
        "pipeline": {
            "__init__.py": "",
            "ingestion_pipeline.py": "",
        },
    }
}


def create_structure(base_path: Path, structure: dict):
    for name, content in structure.items():
        path = base_path / name

        if isinstance(content, dict):
            path.mkdir(parents=True, exist_ok=True)
            create_structure(path, content)
        else:
            if not path.exists():
                path.touch()
                print(f"Created file: {path}")


def main():
    root = Path.cwd()
    create_structure(root, PROJECT_STRUCTURE)
    print("\n✅ Project structure created successfully.")


if __name__ == "__main__":
    main()
