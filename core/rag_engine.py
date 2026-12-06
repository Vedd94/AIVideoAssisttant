
from langchain_ollama import ChatOllama

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from core.vector_store import (
    build_vector_store,
    load_vector_store,
    get_retriever
)


# Initialize local Qwen LLM using Ollama
def get_llm():
    return ChatOllama(
        model="qwen2.5:3b",
        temperature=0.3,
    )


# Convert retrieved documents into a single context string
def format_docs(docs):
    return "\n\n".join(
        [doc.page_content for doc in docs]
    )


# Build RAG chain using a new transcript
def build_rag_chain(transcript: str):

    # Step 1: Create vector store
    vector_store = build_vector_store(transcript)

    # Step 2: Create retriever
    retriever = get_retriever(vector_store, k=4)

    # Step 3: Initialize local LLM
    llm = get_llm()

    # Step 4: Create prompt template
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert meeting assistant.

Answer the user's question based ONLY on the meeting
transcript context provided below.

If the answer is not found in the context, say:
"I could not find this information in the meeting transcript."

Always be concise and precise.
If quoting someone, mention it clearly.

Context from meeting transcript:
{context}""",
        ),
        ("human", "{question}"),
    ])

    # Step 5: Build LCEL RAG pipeline
    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# Load an existing vector store and build RAG chain
def load_rag_chain():

    # Step 1: Load existing vector store
    vector_store = load_vector_store()

    # Step 2: Create retriever
    retriever = get_retriever(vector_store, k=4)

    # Step 3: Initialize local LLM
    llm = get_llm()

    # Step 4: Create prompt
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert meeting assistant.

Answer the user's question based ONLY on the meeting
transcript context provided below.

If the answer is not found in the context, say:
"I could not find this information in the meeting transcript."

Always be concise and precise.

Context from meeting transcript:
{context}""",
        ),
        ("human", "{question}"),
    ])

    # Step 5: Build RAG pipeline
    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# Ask a question about the meeting transcript
def ask_question(rag_chain, question: str) -> str:

    print(f"Question: {question}")

    answer = rag_chain.invoke(question)

    print(f"Answer: {answer}")

    return answer
