
from langchain_ollama import ChatOllama

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda


# Initialize local Qwen model through Ollama
def get_llm():
    return ChatOllama(
        model="qwen2.5:3b",
        temperature=0.2,
    )


# Build a reusable LangChain chain
def build_chain(system_prompt: str):

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{text}"),
    ])

    return (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | prompt
        | llm
        | StrOutputParser()
    )


# 1. Extract Action Items
def extract_action_items(transcript: str) -> str:

    chain = build_chain(
        """You are an expert meeting analyst.

Extract all actionable tasks from the meeting transcript.

For each action item, provide:
- Task description
- Owner (who is responsible)
- Deadline (if mentioned, otherwise write 'Not specified')

Important rules:
- Do not invent task owners or deadlines.
- If the owner is unclear, write 'Not specified'.
- Include only actual commitments or assigned tasks.
- Avoid duplicating action items.

Format the output as a numbered list.

If no action items are found, say:
'No action items found.'
"""
    )

    return chain.invoke(transcript)


# 2. Extract Key Decisions
def extract_key_decisions(transcript: str) -> str:

    chain = build_chain(
        """You are an expert meeting analyst.

Extract all important decisions explicitly made during the meeting.

For each decision:
- State the decision clearly.
- Include the reason or context if mentioned.
- Mention the responsible person or team if specified.

Important rules:
- Distinguish confirmed decisions from suggestions.
- Do not treat discussions or proposals as final decisions.
- Do not invent missing information.

Format the output as a numbered list.

If no decisions are found, say:
'No key decisions found.'
"""
    )

    return chain.invoke(transcript)


# 3. Extract Open Questions
def extract_questions(transcript: str) -> str:

    chain = build_chain(
        """You are an expert meeting analyst.

Extract all unresolved questions and topics requiring follow-up.

For each question, provide:
- Question or unresolved topic
- Person responsible for following up, if mentioned
- Additional context, if available

Important rules:
- Include only unresolved questions.
- Do not include questions that were already answered.
- Do not invent missing information.

Format the output as a numbered list.

If no unresolved questions are found, say:
'No open questions found.'
"""
    )

    return chain.invoke(transcript)
