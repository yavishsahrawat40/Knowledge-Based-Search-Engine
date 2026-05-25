import re

import requests
import streamlit as st


# --- Page Configuration ---
st.set_page_config(
    page_title="KnowledgeBase Search Engine",
    page_icon=":books:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stDeployButton {
        display: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Backend API URL ---
API_URL = "http://127.0.0.1:8000"


def format_answer(answer: str) -> str:
    """Clean up common LLM output so Streamlit can render it as Markdown."""
    if not answer:
        return "No answer found."

    answer = answer.strip()
    answer = re.sub(r"\s+(Additionally,|It's worth noting)", r"\n\n\1", answer)
    answer = re.sub(r"\s+\*\s+", "\n- ", answer)

    formatted_lines = []
    previous_was_blank = False

    for raw_line in answer.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()

        if not line:
            if not previous_was_blank:
                formatted_lines.append("")
            previous_was_blank = True
            continue

        if line.startswith("* "):
            line = f"- {line[2:].strip()}"

        if line.endswith(":") and formatted_lines and formatted_lines[-1] != "":
            formatted_lines.append("")

        formatted_lines.append(line)
        previous_was_blank = False

    return "\n".join(formatted_lines).strip()


def render_sources(sources: list[dict]) -> str:
    if not sources:
        return ""

    source_lines = ["", "---", "#### Sources"]
    for source in sources:
        source_name = source.get("source", "Unknown")
        page = source.get("page", "N/A")
        source_lines.append(f"- **{source_name}** (Page: {page})")

    return "\n".join(source_lines)


# --- UI Components ---
st.title("KnowledgeBase Search Engine")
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
                    st.error(
                        "Connection Error: Could not connect to the backend. "
                        "Is the FastAPI server running?"
                    )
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
                    answer = format_answer(answer_data.get("answer", "No answer found."))
                    sources = answer_data.get("sources", [])
                    full_response = f"{answer}{render_sources(sources)}"
                    message_placeholder.markdown(full_response)
                else:
                    full_response = f"Error: {response.status_code} - {response.text}"
                    message_placeholder.markdown(full_response)

            except requests.exceptions.ConnectionError:
                full_response = "Connection Error: Could not connect to the backend."
                message_placeholder.markdown(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
