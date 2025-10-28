"""Streamlit web UI for the RAG chatbot with session management and streaming."""

import base64
import io
import json
import wave

import streamlit as st
import time
from typing import Dict, Any, List, Optional

from rag_pipeline import EnhancedPipeline
from rag_pipeline.cache import SemanticCache
from rag_pipeline.memory import Memory
from rag_pipeline.index import EnhancedVectorIndex
from rag_pipeline.config import MODEL_EMBED, MODEL_MAIN, MODEL_SMALL
from enhanced_knowledge_base import ProductDoc, create_comprehensive_knowledge_base
from rag_pipeline.knowledge import load_product_docs_from_json
import os


# Page configuration
st.set_page_config(
    page_title="AI Product Assistant",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .assistant-message {
        background-color: #f5f5f5;
        border-left: 4px solid #4caf50;
    }
    .message-header {
        font-weight: bold;
        margin-bottom: 0.5rem;
        font-size: 0.9rem;
    }
    .message-content {
        font-size: 1rem;
        line-height: 1.6;
    }
    .metrics-box {
        background-color: #fff3e0;
        padding: 0.8rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ff9800;
        margin-top: 0.5rem;
        font-size: 0.85rem;
    }
    .tool-badge {
        background-color: #e8f5e9;
        color: #2e7d32;
        padding: 0.2rem 0.6rem;
        border-radius: 1rem;
        font-size: 0.75rem;
        display: inline-block;
        margin: 0.2rem;
    }
    .cache-badge {
        background-color: #fff9c4;
        color: #f57f17;
        padding: 0.2rem 0.6rem;
        border-radius: 1rem;
        font-size: 0.75rem;
        display: inline-block;
        margin: 0.2rem;
    }
    .stTextInput > div > div > input {
        font-size: 1rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_pipeline():
    """Initialize the RAG pipeline (cached across sessions)."""
    with st.spinner("🔄 Loading product knowledge base..."):
        index = EnhancedVectorIndex(MODEL_EMBED)
        
        # Load product data
        product_json_path = os.path.join(os.path.dirname(__file__), "product.json")
        if os.path.exists(product_json_path):
            product_docs = load_product_docs_from_json(product_json_path)
            kb_source = "product.json"
        else:
            product_docs = create_comprehensive_knowledge_base()
            kb_source = "built-in demo dataset"
        
        index.add_product_docs(product_docs)
        index.build()
        
        return index, len(product_docs), kb_source


def initialize_session_state():
    """Initialize session-specific state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "cache" not in st.session_state:
        st.session_state.cache = SemanticCache()
    
    if "memory" not in st.session_state:
        st.session_state.memory = Memory()
    
    if "pipeline" not in st.session_state:
        index, doc_count, kb_source = initialize_pipeline()
        st.session_state.pipeline = EnhancedPipeline(
            index, 
            st.session_state.cache, 
            st.session_state.memory
        )
        st.session_state.doc_count = doc_count
        st.session_state.kb_source = kb_source
    
    if "session_id" not in st.session_state:
        st.session_state.session_id = int(time.time())

    if "pending_clarification" not in st.session_state:
        st.session_state.pending_clarification = None


def format_timings(timings: Dict[str, float]) -> str:
    """Format timing metrics for display."""
    lines = []
    for key, value in timings.items():
        if value > 0:
            lines.append(f"• {key.replace('_', ' ').title()}: {value:.1f}ms")
    return "\n".join(lines)


def format_metrics(result: Dict[str, Any]) -> str:
    """Format result metrics as HTML badges."""
    badges = []
    
    # Category badge
    category = result.get("category", "unknown")
    badges.append(f'<span class="tool-badge">📂 {category}</span>')
    
    # Intent badge
    intent = result.get("intent", "unknown")
    badges.append(f'<span class="tool-badge">🎯 {intent}</span>')
    
    # Cached badge
    if result.get("cached", False):
        badges.append(f'<span class="cache-badge">💾 Cached</span>')
    
    # Tools used
    tools = result.get("tools_used", [])
    if tools:
        for tool in tools:
            badges.append(f'<span class="tool-badge">🔧 {tool}</span>')
    
    # Context reuse
    nlp_metrics = result.get("nlp_metrics", {})
    reuse_sim = nlp_metrics.get("reuse_similarity", 0.0)
    if reuse_sim > 0:
        badges.append(f'<span class="cache-badge">♻️ Reused (sim: {reuse_sim:.2f})</span>')
    
    return " ".join(badges)


def format_clarification_details(state: Optional[Dict[str, Any]]) -> str:
    """Render clarification progress and options as HTML."""
    if not state or not state.get("needs_clarification"):
        return ""

    pending = state.get("pending_question") or {}
    gathered = state.get("gathered_responses") or []

    lines = [
        '<div class="metrics-box" style="background-color: #e8f0fe; border-left-color: #1a73e8;">',
        "<strong>📝 Clarification in progress</strong><br>",
    ]
    progress = state.get("progress")
    if progress:
        lines.append(f"Progress: {progress}<br>")

    if gathered:
        answered = ", ".join(f"{item.get('topic')}: {item.get('answer')}" for item in gathered)
        if answered:
            lines.append(f"Captured: {answered}<br>")

    if pending:
        question_text = pending.get("text")
        if question_text:
            lines.append(f"Next question: {question_text}<br>")
        options = pending.get("options") or []
        if options:
            options_str = ", ".join(options)
            lines.append(f"Options: {options_str}<br>")

    lines.append("</div>")
    return "".join(lines)


def render_message(role: str, content: str, metadata: Dict[str, Any] = None):
    """Render a chat message with styling."""
    css_class = "user-message" if role == "user" else "assistant-message"
    icon = "👤" if role == "user" else "🤖"
    
    html = f"""
    <div class="chat-message {css_class}">
        <div class="message-header">{icon} {role.capitalize()}</div>
        <div class="message-content">{content}</div>
    """
    
    if metadata and role == "assistant":
        # Add metrics badges
        badges = format_metrics(metadata)
        if badges:
            html += f'<div style="margin-top: 0.5rem;">{badges}</div>'

        clarification_html = format_clarification_details(metadata.get("clarification_state"))
        if clarification_html:
            html += clarification_html

        preference_summary = metadata.get("nlp_metrics", {}).get("preference_summary")
        if preference_summary:
            html += f"""
            <div class="metrics-box" style="background-color: #f1f8e9; border-left-color: #8bc34a;">
                <strong>🎯 Preference Profile</strong><br>{preference_summary}
            </div>
            """
        
        # Add timing metrics
        timings = metadata.get("timings_ms", {})
        if timings:
            timing_str = format_timings(timings)
            e2e = timings.get("e2e_ms", 0)
            html += f"""
            <div class="metrics-box">
                <strong>⏱️ Performance:</strong> {e2e:.1f}ms total<br>
                <details>
                    <summary style="cursor: pointer;">Show detailed timings</summary>
                    <pre style="margin-top: 0.5rem; font-size: 0.8rem;">{timing_str}</pre>
                </details>
            </div>
            """
    
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

    if metadata and role == "assistant":
        audio_b64 = metadata.get("audio_wav_base64")
        if audio_b64:
            try:
                audio_bytes = base64.b64decode(audio_b64)
                st.audio(audio_bytes, format="audio/wav")
            except Exception:
                pass


def main():
    """Main application entry point."""
    # Initialize session state
    initialize_session_state()
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🛍️ AI Product Assistant")
        st.markdown("---")
        
        # System info
        st.markdown("#### System Information")
        st.markdown(f"**Main Model:** {MODEL_MAIN}")
        st.markdown(f"**Small Model:** {MODEL_SMALL}")
        st.markdown(f"**Embeddings:** {MODEL_EMBED}")
        st.markdown(f"**Knowledge Base:** {st.session_state.doc_count} documents")
        st.markdown(f"**Source:** {st.session_state.kb_source}")
        
        st.markdown("---")
        
        # Session info
        st.markdown("#### Session Information")
        st.markdown(f"**Session ID:** {st.session_state.session_id}")
        st.markdown(f"**Messages:** {len(st.session_state.messages)}")
        
        # Conversation stats
        total_turns = st.session_state.memory.global_turn_counter
        st.markdown(f"**Total Turns:** {total_turns}")
        
        # Recent contexts
        all_contexts = st.session_state.memory.get_all_recent_tool_contexts()
        st.markdown(f"**Cached Contexts:** {len(all_contexts)}")

        clar_state = st.session_state.pending_clarification
        if clar_state and clar_state.get("needs_clarification"):
            st.markdown("---")
            st.markdown("#### Clarification Flow")
            st.markdown(f"- Category: `{clar_state.get('category', 'unknown')}`")
            st.markdown(f"- Progress: `{clar_state.get('progress', '0/0')}`")
            pending = clar_state.get("pending_question") or {}
            question_text = pending.get("text")
            if question_text:
                st.markdown(f"- Next: {question_text}")
            options = pending.get("options") or []
            if options:
                st.markdown(f"- Options: {', '.join(options)}")
    
        st.markdown("---")
        
        # Clear conversation button
        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.cache = SemanticCache()
            st.session_state.memory = Memory()
            st.session_state.pipeline = EnhancedPipeline(
                st.session_state.pipeline.index,
                st.session_state.cache,
                st.session_state.memory
            )
            st.rerun()
        
        # Export conversation
        if st.button("📥 Export Conversation", use_container_width=True):
            conversation_data = {
                "session_id": st.session_state.session_id,
                "messages": st.session_state.messages,
                "conversation_history": st.session_state.memory.conversation_history
            }
            st.download_button(
                label="Download JSON",
                data=json.dumps(conversation_data, indent=2),
                file_name=f"conversation_{st.session_state.session_id}.json",
                mime="application/json",
                use_container_width=True
            )
        
        st.markdown("---")
        st.markdown("#### About")
        st.markdown("""
        This AI assistant helps you find and compare products using:
        - 🔍 Semantic search
        - 🧠 Context-aware responses
        - ♻️ Smart context reuse
        - ⚡ Real-time streaming
        """)
    
    # Main content area
    st.markdown('<div class="main-header">🛍️ AI Product Assistant</div>', unsafe_allow_html=True)
    st.markdown("Ask me anything about products! I can help you find, compare, and choose the right items.")
    
    # Display chat history
    for message in st.session_state.messages:
        render_message(
            message["role"],
            message["content"],
            message.get("metadata")
        )
    
    # Chat input
    if prompt := st.chat_input("Ask about products... (e.g., 'Show me shampoos for dry hair')"):
        # Add user message to history
        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })
        render_message("user", prompt)
        
        # Create a placeholder for the streaming response
        response_placeholder = st.empty()
        
        # Collect streamed tokens
        streamed_tokens: List[str] = []
        audio_chunks: List[bytes] = []
        
        def stream_callback(token):
            """Callback to handle streaming tokens."""
            if isinstance(token, dict) and token.get("audio"):
                try:
                    audio_chunk = base64.b64decode(token["audio"])
                    audio_chunks.append(audio_chunk)
                except Exception:
                    pass
                return

            if not isinstance(token, str) or not token:
                return

            streamed_tokens.append(token)
            current_text = "".join(streamed_tokens)
            with response_placeholder.container():
                st.markdown(
                    f"""
                    <div class="chat-message assistant-message">
                        <div class="message-header">🤖 Assistant <span style="color: #999; font-size: 0.8rem;">(streaming...)</span></div>
                        <div class="message-content">{current_text}▊</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        
        # Process with pipeline
        try:
            with st.spinner("🤔 Thinking..."):
                result = st.session_state.pipeline.handle(prompt, stream_callback=stream_callback)
            
            # Get the final answer
            answer = result.get("answer", "I couldn't generate a response.")

            audio_wav_b64: Optional[str] = None
            if audio_chunks:
                try:
                    pcm_data = b"".join(audio_chunks)
                    wav_buffer = io.BytesIO()
                    with wave.open(wav_buffer, "wb") as wav_file:
                        wav_file.setnchannels(1)
                        wav_file.setsampwidth(2)
                        wav_file.setframerate(24000)
                        wav_file.writeframes(pcm_data)
                    wav_buffer.seek(0)
                    audio_wav_b64 = base64.b64encode(wav_buffer.read()).decode("ascii")
                except Exception:
                    audio_wav_b64 = None

            if audio_wav_b64:
                result["audio_wav_base64"] = audio_wav_b64

            clar_state = result.get("clarification_state")
            if clar_state and clar_state.get("needs_clarification"):
                st.session_state.pending_clarification = clar_state
            else:
                st.session_state.pending_clarification = None
            
            # Add assistant message to history
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "metadata": result
            })
            
            # Clear placeholder and render final message with full metadata
            response_placeholder.empty()
            render_message("assistant", answer, result)
            
        except Exception as e:
            error_msg = f"❌ An error occurred: {str(e)}"
            response_placeholder.empty()
            st.error(error_msg)
            st.session_state.messages.append({
                "role": "assistant",
                "content": error_msg
            })
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.85rem;">
        Powered by OpenAI GPT-4o • Built with Streamlit • Context-Aware RAG Pipeline
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
