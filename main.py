import os
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from tavily import TavilyClient
import operator


load_dotenv()

llm = ChatGroq(
    model = "llama-3.1-8b-instant",
    temperature = 0,
)

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


#Define State
class ResearchState(TypedDict):
    query:str
    needs_search: bool
    search_results: str
    final_answer: str
    steps: Annotated[list[str], operator.add]


#Agent1 - Analyze Query
def analyze_query(state: ResearchState) -> ResearchState:
    query = state["query"]

    prompt = f"""Analyze the query and determine if it needs web search or we can give a direct answer from general knowledge.

    Query: {query}

    Respond with only 'SEARCH' or 'DIRECT'.
    -search: If it requires recent information, current events, or specific data
    -Direct: If its a general knowledge question that doesn't need real time access

    Response:"""

    response = llm.invoke(prompt)
    needs_search = "SEARCH" in response.content.upper()

    return{
        **state,
        "needs_search": needs_search,
        'steps': [f"Analysed query - needs search: {needs_search}"]
    }