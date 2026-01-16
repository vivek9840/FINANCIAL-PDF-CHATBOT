"""
Streamlit UI for RAG Conversational Agent
"""

import streamlit as st
import os
from main import RAGAgent
from dotenv import load_dotenv

load_dotenv()

# Page config
st.set_page_config(
    page_title="RAG Q&A Agent",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if 'agent' not in st.session_state:
    st.session_state.agent = None
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'pdf_ingested' not in st.session_state:
    st.session_state.pdf_ingested = False

# Sidebar
with st.sidebar:
    st.title("📚 RAG Q&A System")
    st.markdown("---")
    
    # API Key input
    api_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password"
    )
    
    # PDF upload
    uploaded_file = st.file_uploader(
        "Upload PDF Document",
        type=['pdf'],
        help="Upload a PDF to start asking questions"
    )
    
    # Ingest button
    if uploaded_file and api_key:
        if st.button("📥 Ingest PDF", type="primary"):
            with st.spinner("Processing PDF (loading models on first run)..."):
                # Save uploaded file temporarily
                temp_path = f"./temp_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getvalue())
                
                # Initialize agent and ingest
                try:
                    st.session_state.agent = RAGAgent(api_key)
                    st.session_state.agent.ingest_pdf(temp_path)
                    st.session_state.pdf_ingested = True
                    st.session_state.messages = []
                    st.success(f"✅ {uploaded_file.name} ingested successfully!")
                    st.info("💡 Using local embeddings - no API costs for document indexing!")
                    
                    # Clean up
                    os.remove(temp_path)
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
    
    st.markdown("---")
    
    # Settings
    st.subheader("⚙️ Settings")
    show_retrieval = st.checkbox("Show Retrieved Chunks", value=False)
    
    if st.button("🔄 Clear Chat"):
        st.session_state.messages = []
        if st.session_state.agent:
            st.session_state.agent.reset_conversation()
        st.rerun()
    
    st.markdown("---")
    st.caption("Built with LangChain & Gemini")

# Main area
st.title("💬 RAG Conversational Agent")
st.caption("Ask questions grounded in your PDF document")

# Check if ready
if not api_key:
    st.warning("⚠️ Please enter your Gemini API key in the sidebar")
    st.stop()

if not st.session_state.pdf_ingested:
    st.info("👈 Upload a PDF document in the sidebar to get started")
    st.stop()

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        if message["role"] == "assistant" and "citations" in message:
            if message["citations"]:
                st.caption(f"📎 Citations: {', '.join(message['citations'])}")
            
            if "retrieved" in message and show_retrieval:
                with st.expander("🔍 Retrieved Chunks"):
                    for i, chunk in enumerate(message["retrieved"], 1):
                        st.markdown(f"**[{i}] {chunk['citation']}** (Score: {chunk['score']:.4f})")
                        st.markdown(f"Page {chunk['page']}")
                        st.text(chunk['content'][:300] + "...")
                        st.markdown("---")

# Chat input
if prompt := st.chat_input("Ask a question about the document..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = st.session_state.agent.ask(prompt, show_retrieval=False)
            
            # Display answer
            st.markdown(result['answer'])
            
            # Display citations
            if result['citations']:
                st.caption(f"📎 Citations: {', '.join(result['citations'])}")
            
            # Display retrieved chunks if enabled
            if show_retrieval and result['retrieved_chunks']:
                with st.expander("🔍 Retrieved Chunks"):
                    for i, chunk in enumerate(result['retrieved_chunks'], 1):
                        st.markdown(f"**[{i}] {chunk['citation']}** (Score: {chunk['score']:.4f})")
                        st.markdown(f"Page {chunk['page']}")
                        st.text(chunk['content'][:300] + "...")
                        st.markdown("---")
            
            # Show grounding status
            if result['not_found']:
                st.warning("⚠️ Answer not found in the document")
            elif result['is_grounded']:
                st.success("✅ Answer is grounded with citations")
            else:
                st.warning("⚠️ Answer may not be fully grounded")
    
    # Add assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": result['answer'],
        "citations": result['citations'],
        "retrieved": result['retrieved_chunks']
    })