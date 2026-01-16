"""
RAG Conversational Agent with Citations
Supports PDF document Q&A with grounded answers and page-level citations
"""

import os
import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import google.generativeai as genai
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from PyPDF2 import PdfReader
import json
import time


@dataclass
class Chunk:
    """Represents a text chunk with metadata"""
    content: str
    page_num: int
    chunk_id: str
    metadata: Dict


class PDFProcessor:
    """Handles PDF ingestion and text extraction"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[Tuple[int, str]]:
        """Extract text from PDF, preserving page numbers"""
        reader = PdfReader(pdf_path)
        pages = []
        
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text.strip():
                pages.append((page_num, text))
        
        return pages
    
    def create_chunks(self, pages: List[Tuple[int, str]], filename: str) -> List[Chunk]:
        """Create chunks with metadata including page numbers"""
        chunks = []
        
        for page_num, text in pages:
            # Split text into chunks
            page_chunks = self.text_splitter.split_text(text)
            
            for chunk_idx, chunk_text in enumerate(page_chunks):
                chunk_id = f"p{page_num}:c{chunk_idx}"
                chunk = Chunk(
                    content=chunk_text,
                    page_num=page_num,
                    chunk_id=chunk_id,
                    metadata={
                        "page": page_num,
                        "chunk_index": chunk_idx,
                        "source": filename
                    }
                )
                chunks.append(chunk)
        
        return chunks


class VectorStore:
    """Manages vector database for retrieval"""
    
    def __init__(self, api_key: str = None):
        # Use free local embeddings instead of Gemini
        print("Loading embedding model (this may take a moment on first run)...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        print("Embedding model loaded successfully!")
        self.vectorstore = None
        self.chunks = []
    
    def build_index(self, chunks: List[Chunk]):
        """Build FAISS vector index from chunks"""
        self.chunks = chunks
        
        texts = [chunk.content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        
        self.vectorstore = FAISS.from_texts(
            texts=texts,
            embedding=self.embeddings,
            metadatas=metadatas
        )
    
    def retrieve(self, query: str, k: int = 5) -> List[Dict]:
        """Retrieve top-k relevant chunks with scores"""
        if not self.vectorstore:
            return []
        
        docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=k)
        
        results = []
        for doc, score in docs_with_scores:
            results.append({
                "content": doc.page_content,
                "page": doc.metadata.get("page", "unknown"),
                "chunk_index": doc.metadata.get("chunk_index", 0),
                "citation": f"p{doc.metadata.get('page', '?')}:c{doc.metadata.get('chunk_index', '?')}",
                "score": float(score)
            })
        
        return results


class RAGAgent:
    """Conversational RAG agent with grounded answers"""
    
    def __init__(self, api_key: str, model_name: str = "gemini-1.5-flash"):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
        self.vector_store = VectorStore(api_key)
        self.conversation_history = []
        self.confidence_threshold = 0.5
    
    def ingest_pdf(self, pdf_path: str):
        """Ingest and index a PDF document"""
        print(f"Ingesting PDF: {pdf_path}")
        
        # Extract text
        processor = PDFProcessor()
        pages = processor.extract_text_from_pdf(pdf_path)
        print(f"Extracted {len(pages)} pages")
        
        # Create chunks
        filename = os.path.basename(pdf_path)
        chunks = processor.create_chunks(pages, filename)
        print(f"Created {len(chunks)} chunks")
        
        # Build index
        self.vector_store.build_index(chunks)
        print("Vector index built successfully")
    
    def _format_context(self, retrieved_chunks: List[Dict]) -> Tuple[str, List[str]]:
        """Format retrieved chunks into context string"""
        context_parts = []
        citations = []
        
        for i, chunk in enumerate(retrieved_chunks, 1):
            citation = f"[{chunk['citation']}]"
            context_parts.append(f"{citation}\n{chunk['content']}\n")
            citations.append(citation)
        
        return "\n".join(context_parts), citations
    
    def _build_prompt(self, question: str, context: str, chat_history: str) -> str:
        """Build prompt for the LLM"""
        prompt = f"""You are a helpful assistant that answers questions based ONLY on the provided document context.

STRICT RULES:
1. Answer ONLY using information from the context below
2. Include citations [pX:cY] for EVERY claim you make
3. If the answer is not in the context, respond EXACTLY: "Not found in the document."
4. Do not make up, infer, or guess any information
5. For numerical questions, cite the exact page where the number appears
6. Keep answers concise and factual

CONTEXT FROM DOCUMENT:
{context}

CONVERSATION HISTORY:
{chat_history}

QUESTION: {question}

ANSWER (with citations):"""
        
        return prompt
    
    def _generate_with_retry(self, prompt: str, max_retries: int = 3) -> str:
        """Generate content with retry logic for rate limits"""
        for attempt in range(max_retries):
            try:
                response = self.model.generate_content(prompt)
                return response.text
            except Exception as e:
                error_msg = str(e).lower()
                
                # Check if it's a rate limit error
                if "quota" in error_msg or "rate limit" in error_msg or "429" in error_msg:
                    if attempt < max_retries - 1:
                        wait_time = (attempt + 1) * 10  # 10s, 20s, 30s
                        print(f"\n⚠️ Rate limit hit. Waiting {wait_time}s before retry {attempt + 2}/{max_retries}...")
                        time.sleep(wait_time)
                        continue
                    else:
                        return f"Error: Rate limit exceeded. Please wait a moment and try again. ({str(e)})"
                else:
                    return f"Error generating response: {str(e)}"
        
        return "Error: Maximum retries exceeded."
    
    def _parse_answer(self, answer: str, retrieved_chunks: List[Dict]) -> Dict:
        """Parse and validate the model's answer"""
        # Check if answer indicates "not found"
        not_found_patterns = [
            "not found in the document",
            "cannot find",
            "no information",
            "not mentioned in the document"
        ]
        
        is_not_found = any(pattern in answer.lower() for pattern in not_found_patterns)
        
        # Extract citations from answer
        citations_in_answer = re.findall(r'\[p\d+:c\d+\]', answer)
        
        return {
            "answer": answer.strip(),
            "citations": citations_in_answer,
            "is_grounded": len(citations_in_answer) > 0 or is_not_found,
            "not_found": is_not_found
        }
    
    def ask(self, question: str, show_retrieval: bool = True) -> Dict:
        """Ask a question and get a grounded answer"""
        # Retrieve relevant chunks
        retrieved_chunks = self.vector_store.retrieve(question, k=5)
        
        if show_retrieval:
            print("\n" + "="*80)
            print("RETRIEVED CHUNKS:")
            print("="*80)
            for i, chunk in enumerate(retrieved_chunks, 1):
                print(f"\n[{i}] Citation: {chunk['citation']} (Score: {chunk['score']:.4f})")
                print(f"Page: {chunk['page']}")
                print(f"Content: {chunk['content'][:200]}...")
            print("="*80 + "\n")
        
        # Format context
        context, available_citations = self._format_context(retrieved_chunks)
        
        # Build chat history
        chat_history = "\n".join([
            f"Q: {item['question']}\nA: {item['answer']}"
            for item in self.conversation_history[-3:]  # Last 3 turns
        ])
        
        # Generate answer
        prompt = self._build_prompt(question, context, chat_history)
        
        answer_text = self._generate_with_retry(prompt)
        
        # Parse answer
        parsed = self._parse_answer(answer_text, retrieved_chunks)
        
        # Update conversation history
        self.conversation_history.append({
            "question": question,
            "answer": parsed["answer"],
            "citations": parsed["citations"]
        })
        
        return {
            "question": question,
            "answer": parsed["answer"],
            "citations": parsed["citations"],
            "is_grounded": parsed["is_grounded"],
            "not_found": parsed["not_found"],
            "retrieved_chunks": retrieved_chunks if show_retrieval else None
        }
    
    def reset_conversation(self):
        """Reset conversation history"""
        self.conversation_history = []


def main():
    """Main function to run the RAG agent"""
    # Get API key
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not found in environment variables")
        print("Please create a .env file with: GEMINI_API_KEY=your_key_here")
        return
    
    # Initialize agent
    agent = RAGAgent(api_key)
    
    # Get PDF path
    pdf_path = input("Enter PDF path (or press Enter for default './doc.pdf'): ").strip()
    if not pdf_path:
        pdf_path = "./doc.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"Error: PDF file not found at {pdf_path}")
        return
    
    # Ingest PDF
    print("\nIngesting PDF...")
    agent.ingest_pdf(pdf_path)
    print("\nReady for questions!\n")
    
    # Chat loop
    print("="*80)
    print("RAG CONVERSATIONAL AGENT")
    print("Commands: 'quit' to exit, 'reset' to clear history, 'toggle' to show/hide retrieval")
    print("="*80 + "\n")
    
    show_retrieval = True
    
    while True:
        question = input("\nYour question: ").strip()
        
        if not question:
            continue
        
        if question.lower() == 'quit':
            print("Goodbye!")
            break
        
        if question.lower() == 'reset':
            agent.reset_conversation()
            print("Conversation history cleared.")
            continue
        
        if question.lower() == 'toggle':
            show_retrieval = not show_retrieval
            print(f"Retrieval visibility: {'ON' if show_retrieval else 'OFF'}")
            continue
        
        # Get answer
        result = agent.ask(question, show_retrieval=show_retrieval)
        
        # Display result
        print("\n" + "-"*80)
        print("ANSWER:")
        print("-"*80)
        print(result['answer'])
        
        if result['citations']:
            print(f"\nCitations: {', '.join(result['citations'])}")
        
        if result['not_found']:
            print("\n⚠️  Answer not found in document")
        elif result['is_grounded']:
            print("\n✓ Answer is grounded with citations")
        else:
            print("\n⚠️  Warning: Answer may not be fully grounded")
        
        print("-"*80)


if __name__ == "__main__":
    main()