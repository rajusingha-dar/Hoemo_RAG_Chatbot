"""
Interactive RAG Demo
Query your homeopathy knowledge base with natural language
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.generation.llm_generator import LLMGenerator
from src.generation.rag_pipeline import SimpleRAGPipeline


def run_interactive_demo():
    """Run interactive Q&A session with mock data"""
    
    print("=" * 60)
    print("🏥 HOMEOPATHY RAG - INTERACTIVE DEMO")
    print("=" * 60)
    
    # Check API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\n❌ Error: OPENAI_API_KEY not set!")
        print("Set it with: export OPENAI_API_KEY='your-key'")
        return
    
    # Initialize
    print("\nInitializing RAG system...")
    pipeline = SimpleRAGPipeline(api_key=api_key, model="gpt-4o-mini")
    print("✅ Ready!\n")
    
    # Sample context database (simulating retriever output)
    # In production, this would come from your ChromaDB retriever
    REMEDY_DATABASE = {
        "anxiety": [
            {
                "content": """ACONITUM NAPELLUS: Great fear, anxiety, and worry accompany every ailment. 
                Fears death, predicts the day of death. Fears the future, crowds, crossing streets. 
                Physical and mental restlessness. Acute, sudden onset. Complaints from fright or shock.""",
                "metadata": {"remedy_name": "Aconitum Napellus"},
                "score": 0.95
            },
            {
                "content": """ARSENICUM ALBUM: Great anguish and restlessness. Changes place continually. 
                Fear of death, of being left alone. Thinks it useless to take medicine. 
                Despair drives from place to place. Worse at midnight, 1-2 AM.""",
                "metadata": {"remedy_name": "Arsenicum Album"},
                "score": 0.91
            },
            {
                "content": """ARGENTUM NITRICUM: Anticipatory anxiety, fear of heights, claustrophobia. 
                Impulsive, wants to do things in a hurry. Fear of high places, of projecting corners. 
                Peculiar mental impulses. Time passes slowly.""",
                "metadata": {"remedy_name": "Argentum Nitricum"},
                "score": 0.88
            }
        ],
        "headache": [
            {
                "content": """BELLADONNA: Throbbing, pulsating headache. Worse from light, noise, jar. 
                Face red, hot. Pupils dilated. Sudden onset, violent symptoms. 
                Better from pressure, worse bending forward.""",
                "metadata": {"remedy_name": "Belladonna"},
                "score": 0.94
            },
            {
                "content": """BRYONIA: Bursting, splitting headache. Worse from any motion, even moving eyes. 
                Better from pressure, lying still, in dark room. 
                Irritable, wants to be left alone. Thirsty for large quantities.""",
                "metadata": {"remedy_name": "Bryonia"},
                "score": 0.90
            },
            {
                "content": """NUX VOMICA: Headache from overindulgence, mental overwork, loss of sleep. 
                Sensitive to light, noise, odors. Irritable, impatient. 
                Worse morning, from stimulants. Better from rest.""",
                "metadata": {"remedy_name": "Nux Vomica"},
                "score": 0.87
            }
        ],
        "insomnia": [
            {
                "content": """COFFEA CRUDA: Sleeplessness from mental activity, excitement, joy. 
                Mind full of ideas, cannot stop thinking. Nervous agitation. 
                All senses acute. Worse from noise, touch.""",
                "metadata": {"remedy_name": "Coffea Cruda"},
                "score": 0.93
            },
            {
                "content": """NUX VOMICA: Cannot sleep after 3 AM. Wakes feeling unrefreshed. 
                Sleeplessness from mental strain, overwork, stimulants. 
                Irritable, oversensitive. Dreams of quarrels.""",
                "metadata": {"remedy_name": "Nux Vomica"},
                "score": 0.89
            },
            {
                "content": """PASSIFLORA: Restless sleep with mental worry. Ideal for the overworked. 
                Morphine habit. Convulsions in children. 
                Quiets the nervous system without side effects.""",
                "metadata": {"remedy_name": "Passiflora"},
                "score": 0.85
            }
        ],
        "default": [
            {
                "content": """The selection of the proper remedy requires careful attention to the totality 
                of symptoms, including mental state, physical symptoms, modalities (what makes better/worse), 
                and the patient's constitution. Constitutional remedies address the whole person.""",
                "metadata": {"remedy_name": "General Principles"},
                "score": 0.70
            }
        ]
    }
    
    def get_context(query: str):
        """Simple keyword matching to simulate retrieval"""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ["anxiety", "fear", "panic", "worry", "nervous"]):
            return REMEDY_DATABASE["anxiety"]
        elif any(word in query_lower for word in ["headache", "head", "migraine"]):
            return REMEDY_DATABASE["headache"]
        elif any(word in query_lower for word in ["sleep", "insomnia", "sleepless"]):
            return REMEDY_DATABASE["insomnia"]
        else:
            return REMEDY_DATABASE["default"]
    
    # Track costs
    total_cost = 0.0
    total_queries = 0
    
    print("Type your questions about homeopathic remedies.")
    print("Commands: 'quit' to exit, 'cost' to see usage stats\n")
    print("-" * 60)
    
    while True:
        try:
            query = input("\n🔍 Your question: ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if query.lower() == 'cost':
                print(f"\n📊 Session Stats:")
                print(f"   Total queries: {total_queries}")
                print(f"   Total cost: ${total_cost:.6f}")
                continue
            
            # Get context (simulated retrieval)
            context = get_context(query)
            print(f"\n📥 Retrieved {len(context)} relevant chunks...")
            
            # Generate response
            response = pipeline.query_with_context(query, context)
            
            # Display response
            print("\n" + "=" * 60)
            print("💊 RESPONSE")
            print("=" * 60)
            print(f"\n{response.answer}")
            
            print("\n" + "-" * 40)
            print("📚 Sources:")
            for source in response.sources:
                print(f"   • {source['remedy_name']}")
            
            print(f"\n📊 Tokens: {response.total_tokens} | Cost: ${response.cost:.6f}")
            
            # Update stats
            total_cost += response.cost
            total_queries += 1
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
    
    print("\n" + "=" * 60)
    print("👋 Session ended")
    print(f"📊 Total queries: {total_queries}")
    print(f"💰 Total cost: ${total_cost:.6f}")
    print("=" * 60)


if __name__ == "__main__":
    run_interactive_demo()