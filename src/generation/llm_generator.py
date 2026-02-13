"""
LLM Generator Module for Homeopathy RAG System
Uses OpenAI GPT models to generate responses based on retrieved context
"""

import os
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from openai import OpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class GeneratedResponse:
    """Represents the LLM-generated response"""
    answer: str
    sources: List[Dict[str, Any]]
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost: float
    
    def __repr__(self):
        return f"GeneratedResponse(answer='{self.answer[:100]}...', sources={len(self.sources)}, tokens={self.total_tokens})"


class LLMGenerator:
    """
    LLM Generator using OpenAI API
    
    Responsibilities:
    - Build prompts with retrieved context
    - Generate grounded answers
    - Track token usage and costs
    - Handle response formatting
    """
    
    # Pricing per 1M tokens (as of 2024)
    PRICING = {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4-turbo": {"input": 10.00, "output": 30.00},
        "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    }
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.3,
        max_tokens: int = 1024
    ):
        """
        Initialize LLM Generator
        
        Args:
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            model: Model to use (gpt-4o-mini recommended for cost efficiency)
            temperature: Sampling temperature (0.0-1.0, lower = more focused)
            max_tokens: Maximum tokens in response
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY env var or pass api_key parameter.")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        logger.info(f"✅ LLM Generator initialized with model: {model}")
    
    def _build_system_prompt(self) -> str:
        """Build the system prompt for homeopathy RAG"""
        return """You are a knowledgeable homeopathy assistant specializing in Boericke's Materia Medica.

Your role is to provide accurate, helpful information about homeopathic remedies based ONLY on the provided context.

Guidelines:
1. Answer questions using ONLY the information from the provided context
2. If the context doesn't contain relevant information, say so clearly
3. When mentioning remedies, include their key symptoms and indications
4. Be precise about potencies and dosages when mentioned in context
5. Always cite which remedy or section your answer comes from
6. If multiple remedies are relevant, compare their key differentiating symptoms
7. Never make up information not present in the context

Format your responses clearly and professionally."""

    def _build_user_prompt(self, query: str, context_chunks: List[Dict[str, Any]]) -> str:
        """
        Build user prompt with query and retrieved context
        
        Args:
            query: User's question
            context_chunks: List of retrieved chunks with content and metadata
            
        Returns:
            Formatted prompt string
        """
        # Format context chunks
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            remedy_name = chunk.get("metadata", {}).get("remedy_name", "Unknown")
            content = chunk.get("content", chunk.get("text", ""))
            context_parts.append(f"[Source {i}: {remedy_name}]\n{content}")
        
        formatted_context = "\n\n---\n\n".join(context_parts)
        
        prompt = f"""CONTEXT FROM BOERICKE'S MATERIA MEDICA:
{formatted_context}

---

USER QUESTION: {query}

Please provide a comprehensive answer based on the context above. Cite the specific remedies you reference."""

        return prompt
    
    def _calculate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Calculate cost based on token usage"""
        pricing = self.PRICING.get(self.model, {"input": 0.0, "output": 0.0})
        
        input_cost = (prompt_tokens / 1_000_000) * pricing["input"]
        output_cost = (completion_tokens / 1_000_000) * pricing["output"]
        
        return input_cost + output_cost
    
    def generate(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> GeneratedResponse:
        """
        Generate a response using retrieved context
        
        Args:
            query: User's question
            context_chunks: Retrieved chunks from vector store
            temperature: Override default temperature
            max_tokens: Override default max tokens
            
        Returns:
            GeneratedResponse with answer, sources, and usage stats
        """
        temp = temperature if temperature is not None else self.temperature
        max_tok = max_tokens if max_tokens is not None else self.max_tokens
        
        logger.info(f"🤖 Generating response for: {query[:50]}...")
        logger.info(f"   Using {len(context_chunks)} context chunks")
        
        # Build prompts
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(query, context_chunks)
        
        # Call OpenAI API
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=temp,
                max_tokens=max_tok
            )
            
            # Extract response details
            answer = response.choices[0].message.content
            prompt_tokens = response.usage.prompt_tokens
            completion_tokens = response.usage.completion_tokens
            total_tokens = response.usage.total_tokens
            
            # Calculate cost
            cost = self._calculate_cost(prompt_tokens, completion_tokens)
            
            # Extract source information
            sources = [
                {
                    "remedy_name": chunk.get("metadata", {}).get("remedy_name", "Unknown"),
                    "chunk_id": chunk.get("id", chunk.get("chunk_id", f"chunk_{i}")),
                    "score": chunk.get("score", 0.0)
                }
                for i, chunk in enumerate(context_chunks)
            ]
            
            logger.info(f"✅ Response generated: {total_tokens} tokens, ${cost:.6f}")
            
            return GeneratedResponse(
                answer=answer,
                sources=sources,
                model=self.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                cost=cost
            )
            
        except Exception as e:
            logger.error(f"❌ Generation failed: {e}")
            raise
    
    def generate_with_streaming(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        callback: callable = None
    ):
        """
        Generate response with streaming output
        
        Args:
            query: User's question
            context_chunks: Retrieved chunks
            callback: Function to call for each chunk (receives text chunk)
            
        Yields:
            Text chunks as they're generated
        """
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(query, context_chunks)
        
        logger.info(f"🤖 Streaming response for: {query[:50]}...")
        
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True
            )
            
            full_response = ""
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    text = chunk.choices[0].delta.content
                    full_response += text
                    if callback:
                        callback(text)
                    yield text
            
            logger.info(f"✅ Streaming complete: {len(full_response)} chars")
            
        except Exception as e:
            logger.error(f"❌ Streaming failed: {e}")
            raise


# Convenience function for quick testing
def create_generator(api_key: Optional[str] = None, model: str = "gpt-4o-mini") -> LLMGenerator:
    """Create an LLM generator with default settings"""
    return LLMGenerator(api_key=api_key, model=model)