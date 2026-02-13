"""
HomeoRAG Streamlit UI

Interactive web interface for the Homeopathy RAG system.

Usage:
    streamlit run streamlit_app.py

Features:
- Chat interface for Q&A
- Toggle reranking on/off
- View source chunks
- Cost tracking
- Section filtering
"""

import os
import sys
import time
from pathlib import Path

import streamlit as st

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Set page config first
st.set_page_config(
    page_title="HomeoRAG - Homeopathy Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =============================================================================
# INITIALIZATION
# =============================================================================

@st.cache_resource
def initialize_pipeline():
    """Initialize RAG components (cached)."""
    from dotenv import load_dotenv
    load_dotenv()
    
    from src.config import OPENAI_API_KEY, LLM_CONFIG, EMBEDDING_CONFIG
    from src.vectorstore.vectorstore import ChromaVectorStore, ChromaConfig
    from src.embeddings.embeddings import OpenAIEmbeddingGenerator, EmbeddingConfig
    from src.reranking.reranking import CrossEncoderReranker, RerankerConfig
    from openai import OpenAI
    
    # ChromaDB
    chroma_config = ChromaConfig(
        mode="docker",
        host="localhost", 
        port=8000,
        collection_name="homeo_remedies"
    )
    vector_store = ChromaVectorStore(chroma_config)
    vector_store.get_or_create_collection()
    
    # Embedder
    embedding_config = EmbeddingConfig(model=EMBEDDING_CONFIG["model"])
    embedder = OpenAIEmbeddingGenerator(embedding_config)
    
    # Reranker
    reranker_config = RerankerConfig(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k=5,
        initial_k=15
    )
    reranker = CrossEncoderReranker(reranker_config)
    
    # LLM
    llm_client = OpenAI(api_key=OPENAI_API_KEY)
    
    return {
        "vector_store": vector_store,
        "embedder": embedder,
        "reranker": reranker,
        "llm_client": llm_client,
        "config": LLM_CONFIG
    }


def query_rag(question: str, pipeline: dict, use_reranking: bool, top_k: int, section_filter: str = None):
    """Execute RAG query."""
    from src.config import LLM_CONFIG
    
    timings = {}
    
    # Retrieve
    start = time.time()
    where = {"section": section_filter.upper()} if section_filter else None
    initial_k = 15 if use_reranking else top_k
    
    results = pipeline["vector_store"].search_by_text(
        query_text=question,
        embedding_generator=pipeline["embedder"],
        n_results=initial_k,
        where=where
    )
    timings["retrieval"] = (time.time() - start) * 1000
    
    # Rerank
    if use_reranking:
        start = time.time()
        results = pipeline["reranker"].rerank(question, results, top_k=top_k)
        timings["reranking"] = (time.time() - start) * 1000
    else:
        results = results[:top_k]
        timings["reranking"] = 0
    
    if not results:
        return None, None, timings
    
    # Build prompt
    context_parts = []
    for i, r in enumerate(results, 1):
        remedy = r.get("metadata", {}).get("remedy_name", "Unknown")
        section = r.get("metadata", {}).get("section", "")
        content = r.get("document", r.get("content", ""))
        context_parts.append(f"[Source {i}: {remedy} - {section}]\n{content}")
    
    context_text = "\n\n---\n\n".join(context_parts)
    
    system_prompt = """You are a knowledgeable homeopathy assistant specializing in Boericke's Materia Medica.
Answer questions using ONLY the provided context. Cite which remedies you reference."""

    user_prompt = f"""CONTEXT:
{context_text}

QUESTION: {question}

Provide a comprehensive answer based on the context above."""

    # Generate
    start = time.time()
    response = pipeline["llm_client"].chat.completions.create(
        model=LLM_CONFIG["model"],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=LLM_CONFIG["temperature"],
        max_tokens=LLM_CONFIG["max_tokens"]
    )
    timings["generation"] = (time.time() - start) * 1000
    
    answer = response.choices[0].message.content
    usage = {
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
        "cost": (response.usage.prompt_tokens / 1_000_000 * 0.15) + 
                (response.usage.completion_tokens / 1_000_000 * 0.60)
    }
    
    return answer, results, timings, usage


# =============================================================================
# UI
# =============================================================================

def main():
    # Header
    st.title("🏥 HomeoRAG")
    st.markdown("*AI-powered Homeopathy Assistant using Boericke's Materia Medica*")
    
    # Initialize pipeline
    with st.spinner("Loading RAG system..."):
        try:
            pipeline = initialize_pipeline()
            stats = pipeline["vector_store"].get_collection_stats()
            st.sidebar.success(f"✅ Connected: {stats['total_documents']} chunks")
        except Exception as e:
            st.error(f"❌ Failed to initialize: {e}")
            st.info("Make sure ChromaDB is running: `docker start chromadb`")
            return
    
    # Sidebar settings
    st.sidebar.header("⚙️ Settings")
    
    use_reranking = st.sidebar.checkbox(
        "🔄 Use Reranking",
        value=True,
        help="Cross-encoder reranking improves relevance but adds ~150ms latency"
    )
    
    top_k = st.sidebar.slider(
        "📊 Number of Sources",
        min_value=1,
        max_value=10,
        value=5,
        help="Number of source chunks to retrieve"
    )
    
    sections = ["All", "MIND", "HEAD", "STOMACH", "RESPIRATORY", "SKIN", "FEVER", "EXTREMITIES"]
    section_filter = st.sidebar.selectbox(
        "🔍 Filter by Section",
        sections,
        help="Filter retrieval by body section"
    )
    if section_filter == "All":
        section_filter = None
    
    st.sidebar.divider()
    
    # Session stats
    if "total_cost" not in st.session_state:
        st.session_state.total_cost = 0.0
        st.session_state.total_queries = 0
    
    st.sidebar.metric("💰 Session Cost", f"${st.session_state.total_cost:.4f}")
    st.sidebar.metric("📊 Queries", st.session_state.total_queries)
    
    if st.sidebar.button("🔄 Reset Session"):
        st.session_state.total_cost = 0.0
        st.session_state.total_queries = 0
        st.session_state.messages = []
        st.rerun()
    
    # Chat interface
    st.divider()
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message:
                with st.expander("📚 View Sources"):
                    for i, src in enumerate(message["sources"], 1):
                        st.markdown(f"**{i}. {src['remedy']}** ({src['section']})")
                        score_text = f"Similarity: {src['similarity']:.1%}"
                        if src.get('rerank'):
                            score_text += f" → Rerank: {src['rerank']:.1%}"
                        st.caption(score_text)
                        st.text(src['content'][:300] + "...")
                        st.divider()
    
    # Chat input
    if prompt := st.chat_input("Ask about homeopathic remedies..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer, results, timings, usage = query_rag(
                        prompt, pipeline, use_reranking, top_k, section_filter
                    )
                    
                    if answer:
                        st.markdown(answer)
                        
                        # Update stats
                        st.session_state.total_cost += usage["cost"]
                        st.session_state.total_queries += 1
                        
                        # Format sources for storage
                        sources = []
                        for r in results:
                            sources.append({
                                "remedy": r.get("metadata", {}).get("remedy_name", "Unknown"),
                                "section": r.get("metadata", {}).get("section", ""),
                                "content": r.get("document", r.get("content", "")),
                                "similarity": r.get("similarity", r.get("original_score", 0)),
                                "rerank": r.get("rerank_score")
                            })
                        
                        # Show sources
                        with st.expander("📚 View Sources"):
                            for i, src in enumerate(sources, 1):
                                st.markdown(f"**{i}. {src['remedy']}** ({src['section']})")
                                score_text = f"Similarity: {src['similarity']:.1%}"
                                if src.get('rerank'):
                                    score_text += f" → Rerank: {src['rerank']:.1%}"
                                st.caption(score_text)
                                st.text(src['content'][:300] + "...")
                                st.divider()
                        
                        # Show metrics
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("⏱️ Total", f"{sum(timings.values()):.0f}ms")
                        col2.metric("🔍 Retrieval", f"{timings['retrieval']:.0f}ms")
                        col3.metric("🔄 Rerank", f"{timings['reranking']:.0f}ms")
                        col4.metric("💰 Cost", f"${usage['cost']:.4f}")
                        
                        # Save to history
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources
                        })
                    else:
                        st.warning("No relevant information found. Try a different question.")
                        
                except Exception as e:
                    st.error(f"Error: {e}")
    
    # Example questions
    st.divider()
    st.subheader("💡 Example Questions")
    
    examples = [
        "What remedies help with anxiety and fear?",
        "What are the symptoms of Arsenicum Album?",
        "Which remedy is good for stomach pain after eating?",
        "What helps with headaches that are worse from light?",
        "Compare Aconitum and Arsenicum for anxiety."
    ]
    
    cols = st.columns(len(examples))
    for i, example in enumerate(examples):
        if cols[i].button(f"📝", key=f"ex_{i}", help=example):
            st.session_state.messages.append({"role": "user", "content": example})
            st.rerun()


if __name__ == "__main__":
    main()