import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
import os
from datetime import datetime

# Load environment variables
load_dotenv()

def generate_response_stream(messages, model):
    """Generate streaming response from the AI model"""
    try:
        for chunk in model.stream(messages):
            if chunk.content:
                yield chunk.content
    except Exception as e:
        yield f"Error: {str(e)}"

def clear_chat_history():
    """Clear the chat history"""
    st.session_state.messages = []

def export_chat():
    """Export chat history as text"""
    if not st.session_state.messages:
        return "No messages to export"
    
    export_text = f"Chat Export - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    export_text += "=" * 50 + "\n\n"
    
    for message in st.session_state.messages:
        if isinstance(message, HumanMessage):
            export_text += f"👤 User: {message.content}\n\n"
        elif isinstance(message, AIMessage):
            export_text += f"🤖 Assistant: {message.content}\n\n"
    
    return export_text

def main():
    # Configure the page
    st.set_page_config(
        page_title="AI Chat Assistant",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Main title
    st.title("🤖 AI Chat Assistant")
    st.markdown("*Build amazing conversations with AI*")
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        st.error("⚠️ OpenAI API key not found! Please set OPENAI_API_KEY in your .env file")
        st.stop()
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
        # Add a welcome message
        welcome_msg = AIMessage(content="Hello! I'm your AI assistant. How can I help you today?")
        st.session_state.messages.append(welcome_msg)
    
    # Sidebar for settings
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model selection
        model_option = st.selectbox(
            "AI Model",
            ["gpt-4o-mini", "gpt-4o"],
            index=0,
            help="gpt-4o-mini: Fast and cost-effective\ngpt-4o: Most capable"
        )
        
        # Temperature control
        temperature = st.slider(
            "Creativity Level",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.1,
            help="Lower = more focused, Higher = more creative"
        )
        
        # Initialize or update the model
        if "chat_model" not in st.session_state or st.session_state.get("current_model") != model_option:
            st.session_state.current_model = model_option
            st.session_state.chat_model = ChatOpenAI(
                model=model_option,
                temperature=temperature,
                api_key=os.getenv("OPENAI_API_KEY"),
                streaming=True
            )
        
        st.markdown("---")
        
        # Chat management
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear", use_container_width=True):
                clear_chat_history()
                st.rerun()
        
        with col2:
            if st.button("📥 Export", use_container_width=True):
                export_text = export_chat()
                st.download_button(
                    label="Download Chat",
                    data=export_text,
                    file_name=f"chat_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain"
                )
        
        # Statistics
        st.markdown("---")
        st.markdown("📊 **Statistics**")
        st.metric("Messages", len(st.session_state.messages))
        st.metric("Model", model_option)
        
        # Tips
        st.markdown("---")
        st.markdown("💡 **Tips**")
        st.markdown("• Ask follow-up questions")
        st.markdown("• Be specific in your requests")
        st.markdown("• Try different creativity levels")
    
    # Main chat interface
    st.markdown("---")
    
    # Display chat messages
    for message in st.session_state.messages:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)
    
    # Chat input
    if prompt := st.chat_input("Ask me anything..."):
        # Add user message
        user_message = HumanMessage(content=prompt)
        st.session_state.messages.append(user_message)
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate and display AI response
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            
            # Stream the response
            try:
                for chunk in generate_response_stream(st.session_state.messages, st.session_state.chat_model):
                    full_response += chunk
                    response_placeholder.markdown(full_response + "▌")
                
                # Finalize response
                response_placeholder.markdown(full_response)
                
                # Add to history
                ai_message = AIMessage(content=full_response)
                st.session_state.messages.append(ai_message)
                
            except Exception as e:
                st.error(f"❌ Error generating response: {str(e)}")
                st.error("Please check your API key and internet connection")

if __name__ == "__main__":
    main()