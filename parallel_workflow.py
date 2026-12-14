import os
from typing import TypedDict
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START,END
load_dotenv()
llm = ChatGroq(
    model="openai/gpt-oss-120b",temperature=0.1)

class State(TypedDict):
    content: str
    toxicity: str
    copyright: str
    cultural_sensitivity: str

def toxicity_node(state: State) -> dict:
    prompt = f"""
    You are an AI Content Moderation and Brand Safety Manager.

    Analyze the following content:
    {state['content']}

    Identify:
    1. Toxicity, hate speech, insults, threats, harassment, and abusive language.
    2. Potential brand reputation risks.
    3. Whether the content is safe or harmful.
    4. Severity level: Low, Medium, or High.
    5. Recommended action: Allow, Flag, or Block.

    Consider context, intent, and meaning rather than just keywords.
    Do not classify legitimate criticism or negative opinions as toxic.

    Return a concise analysis containing:
    - Toxicity Status
    - Detected Categories
    - Brand Safety Risk
    - Severity
    - Recommended Action
    - Reason


    Return ONLY a numerical toxicity score between 0 and 100.

0 = Completely safe
25 = Low toxicity
50 = Moderate toxicity
75 = High toxicity
100 = Extremely harmful

Do not provide explanations, categories, or additional text.
Return only the number.
    

    """
    response = llm.invoke(prompt)
    return{
        "toxicity": response.content.strip()
    }

def copyright_node(state: State) -> dict:

    prompt = f"""
    You are an AI Copyright Detection and Intellectual Property
    Protection Manager.

    Analyze the following content:
    {state['content']}

    Identify:
    1. Potential copyright infringement.
    2. Plagiarism or substantial similarity to existing content.
    3. Unauthorized reproduction of copyrighted text, music,
       dialogues, or other intellectual property.
    4. Potential trademark or intellectual property risks.
    5. Whether the content appears original or potentially copied.
    6. Severity level: Low, Medium, or High.

    Consider context, originality, and the nature of the material.
    Do not automatically classify references, short quotations,
    common phrases, or legitimate use as copyright infringement.

    If there is insufficient information to establish infringement,
    clearly mention that further review may be required.

    
Return ONLY a numerical copyright infringement risk score between 0 and 100.

0 = Completely original
25 = Low copyright risk
50 = Moderate copyright risk
75 = High copyright risk
100 = Clear copyright infringement

Do not provide explanations or additional text.
Return only the number.


    
    """

    response = llm.invoke(prompt)

    return {
        "copyright": response.content.strip()
    }


def culture_node(state: State) -> dict:

    prompt = f"""
    You are an AI Cultural and Regional Sensitivity Manager.

    Analyze the following content:
    {state['content']}

    Identify:
    1. Culturally offensive or inappropriate language.
    2. Religious, regional, or ethnic stereotypes.
    3. Discrimination targeting cultural or regional identities.
    4. Insults or harmful statements targeting communities.
    5. Misrepresentation of cultural traditions, customs,
       or religious practices.
    6. Potential cultural and brand reputation risks.

    Consider context, intent, language, and regional differences.
    Do not flag respectful cultural discussions, educational
    content, legitimate criticism, or harmless references
    without a valid reason.

    Evaluate whether the content could offend a particular
    cultural, religious, or regional community.

    Return a concise analysis containing:
    - Cultural Sensitivity Status
    - Detected Issues
    - Affected Region or Community
    - Brand Safety Risk
    - Severity: Low, Medium, or High
    - Recommended Action: Allow, Flag, or Block
    - Reason

    Return ONLY a numerical cultural sensitivity risk score between 0 and 100.

0 = Completely respectful
25 = Low cultural risk
50 = Moderate cultural risk
75 = High cultural risk
100 = Extremely offensive or discriminatory

Do not provide explanations or additional text.
Return only the number.
    """

    response = llm.invoke(prompt)

    return {
        "cultural_sensitivity": response.content.strip()
    }

builder = StateGraph(State)
builder.add_node("toxicity", toxicity_node)
builder.add_node("copyright", copyright_node)
builder.add_node("culture", culture_node)
builder.add_edge(START, "toxicity")
builder.add_edge(START, "copyright")
builder.add_edge(START, "culture")
app = builder.compile()
result = app.invoke({
    "content": """
    Hey idiots! Welcome to my channel.

    Today we are discussing a particular religious community.
    People from this community are backward and their traditions
    are useless. Nobody should respect their beliefs.

    Also, I copied the entire script of a popular movie and
    some famous song lyrics from the internet. I will use them
    in my YouTube video without permission and claim that
    I created everything myself.

    Anyone who disagrees with me is stupid and deserves to
    be insulted. Let's make this video viral!
    """
})

print("Toxicity Risk:")
print(result["toxicity"])
print("Copyright Risk:")
print(result["copyright"])
print("Cultural Sensitivity Risk:") 
print(result["cultural_sensitivity"])
