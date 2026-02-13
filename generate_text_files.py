"""
One-time script to generate cleaned_text.txt and remedies_summary.csv
from the existing preprocessed_remedies.json

Run: uv run python generate_text_files.py
"""

import json
import csv
from pathlib import Path


def main():
    data_dir = Path("data")
    json_path = data_dir / "preprocessed_remedies.json"
    
    # Check if JSON exists
    if not json_path.exists():
        print(f"❌ File not found: {json_path}")
        print("   Run the pipeline first to generate preprocessed_remedies.json")
        return
    
    # Load JSON
    print(f"📂 Loading: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    remedies = data.get("remedies", [])
    print(f"✅ Loaded {len(remedies)} remedies")
    
    # =========================================
    # Generate cleaned_text.txt
    # =========================================
    txt_path = data_dir / "cleaned_text.txt"
    print(f"\n📄 Generating: {txt_path}")
    
    with open(txt_path, "w", encoding="utf-8") as f:
        for remedy in remedies:
            f.write("=" * 60 + "\n")
            f.write(f"{remedy['name']}\n")
            f.write("=" * 60 + "\n")
            
            if remedy.get("synonyms"):
                f.write(f"Synonyms: {', '.join(remedy['synonyms'])}\n")
            
            f.write("\n")
            f.write(remedy.get("text", ""))
            f.write("\n\n")
    
    print(f"✅ Saved: {txt_path} ({txt_path.stat().st_size / 1024:.1f} KB)")
    
    # =========================================
    # Generate remedies_summary.csv
    # =========================================
    csv_path = data_dir / "remedies_summary.csv"
    print(f"\n📊 Generating: {csv_path}")
    
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "name", "synonyms", "text_length",
            "token_count", "section_count", "sections"
        ])
        
        for r in remedies:
            writer.writerow([
                r.get("id", ""),
                r.get("name", ""),
                "; ".join(r.get("synonyms", [])),
                len(r.get("text", "")),
                len(r.get("tokens", [])),
                len(r.get("sections", {})),
                ", ".join(r.get("sections", {}).keys())
            ])
    
    print(f"✅ Saved: {csv_path} ({csv_path.stat().st_size / 1024:.1f} KB)")
    
    # =========================================
    # Summary
    # =========================================
    print("\n" + "=" * 60)
    print("📁 Files in data/ folder:")
    print("=" * 60)
    for f in sorted(data_dir.glob("*")):
        if f.is_file():
            size = f.stat().st_size / 1024
            print(f"   {f.name:<35} {size:>8.1f} KB")


if __name__ == "__main__":
    main()