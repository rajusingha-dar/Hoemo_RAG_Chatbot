"""
Test script for LLM Generator
Run this to verify your OpenAI integration works
"""

import os
import sys
from dotenv import load_dotenv
load_dotenv()

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.generation.llm_generator import LLMGenerator


def test_generator():
    """Test the LLM generator with mock context"""
    
    print("=" * 60)
    print("🧪 TESTING LLM GENERATOR")
    print("=" * 60)
    
    # Check for API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\n❌ Error: OPENAI_API_KEY environment variable not set!")
        print("\nSet it with:")
        print("  export OPENAI_API_KEY='your-api-key-here'")
        return False
    
    print("\n✅ API key found")
    
    # Initialize generator
    print("\n1️⃣ Initializing LLM Generator...")
    try:
        generator = LLMGenerator(
            api_key=api_key,
            model="gpt-4o-mini",  # Cost-effective model
            temperature=0.3
        )
        print("   ✅ Generator initialized")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        return False
    
    # Mock context chunks (simulating retriever output)
    mock_chunks = [
        {
            "content": """ACONITUM NAPELLUS (Aconite)
            
A state of fear, anxiety; anguish of mind and body. Physical and mental restlessness, fright, 
is the most characteristic manifestation of Aconite. Acute, sudden, and violent invasion, with 
fever, call for it. Does not want to be touched. Sudden and great sinking of strength. 
Complaints and tension caused by exposure to dry, cold weather, draught of cold air, checked perspiration, 
also complaints from very hot weather, especially gastrointestinal disturbances, etc.

Mind: Great fear, anxiety, and worry accompany every ailment, however trivial. Delirium is 
characterized by unhappiness worry, fear, raving, rarely unconsciousness. Forebodings and fears. 
Fears death but believes that he will soon die; predicts the day. Fears the future, a crowd, 
crossing the street. Restlessness, tossing about. Tendency to start. Imagination acute, clairvoyance.

Head: Fullness; heavy, pulsating, hot, bursting, burning undulating sensation. Intercranial pressure. 
Burning headache, as if brain were moved by boiling water.""",
            "metadata": {
                "remedy_name": "Aconitum Napellus",
                "section": "Mind, Head"
            },
            "score": 0.92,
            "id": "chunk_001"
        },
        {
            "content": """ARSENICUM ALBUM (Arsenic)

A profoundly acting remedy on every organ and tissue. Its clear-cut characteristic symptoms and 
correspondence to many severe types of disease make its homeopathic employment constant and certain.
Great prostration, with rapid sinking of the vital forces; fainting. The disposition is:

Mind: Great anguish and restlessness. Changes place continually. Fears, of death, of being left alone. 
Great fear, with cold sweat. Thinks it useless to take medicine. Suicidal. Hallucinations of smell and sight. 
Despair drives him from place to place. Miserly, malicious, selfish, lacks courage. General sensibility increased.

Head: Headaches relieved by cold, other symptoms worse. Periodical burning pains, with restlessness; 
with cold skin. Hemicrania, with icy feeling of scalp and great weakness.""",
            "metadata": {
                "remedy_name": "Arsenicum Album",
                "section": "Mind, Head"
            },
            "score": 0.87,
            "id": "chunk_002"
        },
        {
            "content": """GELSEMIUM (Yellow Jasmine)

Centers its action upon the nervous system, causing various degrees of motor paralysis. 
General prostration. Dizziness, drowsiness, dullness, and trembling. Slow pulse, tired feeling, mental apathy.

Mind: Desire to be quiet, to be left alone. Dullness, languor, listless. "Dopey" state. 
Apathy regarding his illness. Absolute lack of fear. Delirious on falling asleep. 
Emotional excitement, fear, etc., lead to bodily ailments. Bad effects from fright, fear, exciting news.

Head: Vertigo, spreading from occiput. Heaviness of head; band-feeling around and occipital headache. 
Dull, heavy ache, with heaviness of eyelids; bruised sensation. Headache, with muscular soreness of neck.""",
            "metadata": {
                "remedy_name": "Gelsemium",
                "section": "Mind, Head"
            },
            "score": 0.81,
            "id": "chunk_003"
        }
    ]
    
    # Test query
    test_query = "What are the best homeopathic remedies for anxiety and fear?"
    
    print(f"\n2️⃣ Testing generation...")
    print(f"   Query: {test_query}")
    print(f"   Context chunks: {len(mock_chunks)}")
    
    try:
        response = generator.generate(test_query, mock_chunks)
        
        print("\n" + "=" * 60)
        print("📝 GENERATED RESPONSE")
        print("=" * 60)
        print(f"\n{response.answer}")
        
        print("\n" + "-" * 60)
        print("📊 STATISTICS")
        print("-" * 60)
        print(f"Model: {response.model}")
        print(f"Prompt tokens: {response.prompt_tokens}")
        print(f"Completion tokens: {response.completion_tokens}")
        print(f"Total tokens: {response.total_tokens}")
        print(f"Cost: ${response.cost:.6f}")
        
        print("\n📚 SOURCES:")
        for i, source in enumerate(response.sources, 1):
            print(f"   {i}. {source['remedy_name']} (score: {source['score']:.2f})")
        
        print("\n" + "=" * 60)
        print("✅ TEST PASSED!")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"\n❌ Generation failed: {e}")
        return False


def test_streaming():
    """Test streaming generation"""
    
    print("\n" + "=" * 60)
    print("🌊 TESTING STREAMING GENERATION")
    print("=" * 60)
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ API key not set, skipping streaming test")
        return
    
    generator = LLMGenerator(api_key=api_key, model="gpt-4o-mini")
    
    mock_chunks = [
        {
            "content": "ARNICA MONTANA: Great remedy for trauma, bruising, and shock. Mind: Says there is nothing the matter with him. Wants to be left alone. Aversion to being approached.",
            "metadata": {"remedy_name": "Arnica Montana"},
            "score": 0.95,
            "id": "chunk_arnica"
        }
    ]
    
    print("\nStreaming response:\n")
    print("-" * 40)
    
    for chunk in generator.generate_with_streaming(
        "Tell me about Arnica for injuries",
        mock_chunks
    ):
        print(chunk, end="", flush=True)
    
    print("\n" + "-" * 40)
    print("\n✅ Streaming test complete!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test LLM Generator")
    parser.add_argument(
        "--mode",
        choices=["basic", "streaming", "all"],
        default="basic",
        help="Test mode: basic, streaming, or all"
    )
    
    args = parser.parse_args()
    
    if args.mode in ["basic", "all"]:
        test_generator()
    
    if args.mode in ["streaming", "all"]:
        test_streaming()