

import os
from typing import TypedDict

class State(TypedDict):
    queries: str
    editor_node: str
    script: str
    final_output: str


from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.7
)


def editor_node(state: State) -> dict:

    prompt = f"""
You are a professional Hinglish scriptwriter who specializes
in creating engaging, informative, and conversational scripts.

User Instructions:
{state['queries']}

Your Tasks:
1. Understand the given topic and user requirements.
2. Write a complete and engaging script in natural Hinglish.
3. Use a combination of Hindi and English (Hinglish).
4. Keep technical terms in English wherever appropriate.
5. Use simple language that is easy to understand.
6. Start with an interesting hook to grab the audience's attention.
7. Maintain a smooth flow between different points.
8. Include relevant examples wherever necessary.
9. Make the script conversational, engaging, and natural to speak.
10. Avoid unnecessary repetition and overly complicated sentences.
11. End with a strong conclusion.

Important:
- Write Hindi words in Roman English (e.g., "Aaj hum baat karenge").
- Do not write in pure Hindi or overly formal English.
- Maintain the original meaning and factual accuracy.
- Return only the final script.
"""

    response = llm.invoke(prompt)

    return {
        "editor_node": response.content.strip()
    }

def script(state: State) -> dict:

    prompt = f"""
    You are an expert Hinglish script writer.

    Input Content:
    {state['editor_node']}

    Your Tasks:
    1. Rewrite the given content into natural Hinglish.
    2. Use a combination of Hindi and English.
    3. Keep technical terms in English.
    4. Make the language conversational and engaging.
    5. Ensure the script sounds natural when spoken.
    6. Maintain the original meaning and important information.
    7. Avoid unnecessary repetition.
    8. Return only the final Hinglish script.

    """

    response = llm.invoke(prompt)

    return {
        "final_output": response.content.strip()
    }


from langgraph.graph import StateGraph, START, END

graph = StateGraph(State)
graph.add_node("editor", editor_node)
graph.add_node("script", script)
graph.add_edge(START, "editor")
graph.add_edge("editor", "script")  
graph.add_edge("script", END)

app = graph.compile()
res = app.invoke({
    "queries": "Create a script for a YouTube video about the benefits of meditation for mental health.",
})

print(res["final_output"])

