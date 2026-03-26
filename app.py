from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llm import GeminiLLM
import streamlit as st

st.set_page_config(page_title="Ananth", layout="wide")
st.title("Document-Based Q&A with Gemini LLM")

if "GOOGLE_API_KEY" not in st.secrets:
    st.error("API key not found. Add GOOGLE_API_KEY in Streamlit Secrets.")
    st.stop()

llm = GeminiLLM()

st.sidebar.title("Document Input")
uploaded_file = st.sidebar.file_uploader("Upload Text File", type=["txt"])

context_data = ""

if uploaded_file is not None:
    try:
        text_data = uploaded_file.read().decode("utf-8")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )

        chunks = splitter.create_documents([text_data])
        context_data = "\n".join([chunk.page_content for chunk in chunks])

        st.sidebar.success(f"{len(chunks)} segments created")

    except Exception as e:
        st.sidebar.error("Error processing file")

prompt_template = PromptTemplate(
    input_variables=["context", "history", "question"],
    template="""
You are an AI assistant.

Use only the given context to answer.

Context:
{context}

Conversation:
{history}

Question:
{question}

Answer:
"""
)

chain = prompt_template | llm

if "chat_log" not in st.session_state:
    st.session_state.chat_log = []

for msg in st.session_state.chat_log:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("Ask your question")

if user_input:
    st.session_state.chat_log.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.write(user_input)

    history = "\n".join([
        f"{m['role']}: {m['content']}"
        for m in st.session_state.chat_log[:-1]
    ])

    try:
        result = chain.invoke({
            "context": context_data if context_data else "No document uploaded.",
            "history": history,
            "question": user_input
        })

        reply = result if isinstance(result, str) else result.content

    except Exception as e:
        reply = "Error generating response. Check API key or model."

    st.session_state.chat_log.append({"role": "assistant", "content": reply})

    with st.chat_message("assistant"):
        st.write(reply)