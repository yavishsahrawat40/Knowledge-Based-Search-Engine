import streamlit as st
import requests
import time

# --- Page Configuration ---
st.set_page_config(
    page_title="KnowledgeBase Search Engine",
    page_icon="📚",
    layout="wide"
)

# --- Backend API URL ---
API_URL = "http://127.0.0.1:8000"

# --- UI Components ---
st.title("📚 KnowledgeBase Search Engine")
st.caption("Upload your documents and ask questions about their content.")

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar for Document Upload ---
with st.sidebar:
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files", type=["pdf"], accept_multiple_files=True
    )

    if st.button("Ingest Documents"):
        if uploaded_files:
            files_to_send = []
            for file in uploaded_files:
                files_to_send.append(("files", (file.name, file.getvalue(), file.type)))

            with st.spinner("Ingesting documents... This may take a moment."):
                try:
                    response = requests.post(f"{API_URL}/ingest", files=files_to_send)
                    if response.status_code == 200:
                        st.success("Documents ingested successfully!")
                    else:
                        st.error(f"Error: {response.status_code} - {response.text}")
                except requests.exceptions.ConnectionError:
                    st.error("Connection Error: Could not connect to the backend. Is the FastAPI server running?")
        else:
            st.warning("Please upload at least one PDF file.")

# --- Main Chat Interface ---
# Display previous chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle user input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get assistant response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        with st.spinner("Searching for an answer..."):
            try:
                response = requests.post(f"{API_URL}/query", json={"question": prompt})

                if response.status_code == 200:
                    answer_data = response.json()
                    answer = answer_data.get("answer", "No answer found.")
                    sources = answer_data.get("sources", [])

                    # Simulate a streaming effect for better UX
                    for chunk in answer.split():
                        full_response += chunk + " "
                        time.sleep(0.05)
                        message_placeholder.markdown(full_response + "▌")
                    message_placeholder.markdown(full_response)
                    
                    # Display sources if available
                    if sources:
                        st.markdown("---")
                        st.subheader("Sources:")
                        for source in sources:
                            st.markdown(f"- **{source.get('source')}** (Page: {source.get('page', 'N/A')})")
                else:
                    full_response = f"Error: {response.status_code} - {response.text}"
                    message_placeholder.markdown(full_response)

            except requests.exceptions.ConnectionError:
                full_response = "Connection Error: Could not connect to the backend."
                message_placeholder.markdown(full_response)
        
    st.session_state.messages.append({"role": "assistant", "content": full_response})