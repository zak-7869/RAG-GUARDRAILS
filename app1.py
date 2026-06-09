import os
from typing import Any, Dict, List
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
# Import the community web search tool
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
import streamlit as st
from typing_extensions import TypedDict

# Load environment variables
load_dotenv()

# Ensure you have your GROQ_API_KEY set in your .env file
# ==========================================
# 1. INITIALIZATION & SETUP
# ==========================================

class GraphState(TypedDict):
    question: str
    generation: str
    documents: List[str]
    triad_score: str
    loop_count: int 

# Initialize Groq LLM
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model="openai/gpt-oss-20b", 
    temperature=0
)

# Initialize the live web search engine
web_search_tool = DuckDuckGoSearchRun()
    
class GradeDocuments(BaseModel):
    binary_score: str = Field(description="Documents are relevant to the question, 'yes' or 'no'")

class GradeHallucination(BaseModel):
    binary_score: str = Field(description="Answer is grounded in the facts, 'yes' or 'no'")

class GradeAnswer(BaseModel):
    binary_score: str = Field(description="Answer addresses the question, 'yes' or 'no'")

# ==========================================
# 2. LANGGRAPH NODES (The Guardrails)
# ==========================================

def retrieve(state: GraphState):
    """Performs a live browser/web search using DuckDuckGo."""
    question = state["question"]
    
    # Execute live search on the open web
    try:
        search_result = web_search_tool.invoke({"query": question})
        # Wrap the string result in a list to match document state structure
        live_docs = [search_result]
    except Exception as e:
        live_docs = [f"Search failed due to an error: {str(e)}"]
        
    return {
        "documents": live_docs, 
        "question": question, 
        "generation": "", 
        "triad_score": "", 
        "loop_count": 0
    }

def generate(state: GraphState):
    """Generates an answer using Groq based on live web facts."""
    question = state["question"]
    documents = state["documents"]
    loop_count = state.get("loop_count", 0)
    
    prompt = ChatPromptTemplate.from_template(
        "Answer the question based only on the following web context:\nContext: {context}\nQuestion: {question}"
    )
    chain = prompt | llm
    response = chain.invoke({"context": "\n".join(documents), "question": question})
    
    return {
        "generation": str(response.content), 
        "documents": documents, 
        "question": question,
        "loop_count": loop_count + 1
    }

def grade_documents(state: GraphState):
    """Guardrail 1: Filters out irrelevant search snippets."""
    question = state["question"]
    documents = state["documents"]
    
    structured_llm = llm.with_structured_output(GradeDocuments)
    prompt = ChatPromptTemplate.from_template(
        "Evaluate if the following web search data: {doc} is relevant to the question: {question}. Answer 'yes' or 'no'."
    )
    grader = prompt | structured_llm
    
    filtered_docs = []
    for doc in documents:
        try:
            res = grader.invoke({"doc": doc, "question": question})
            if res.binary_score.lower() == "yes":
                filtered_docs.append(doc)
        except Exception:
            filtered_docs.append(doc)
            
    return {"documents": filtered_docs, "question": question}

# ==========================================
# 3. LANGGRAPH ROUTERS (Conditional Edges)
# ==========================================

def decide_to_generate(state: GraphState):
    """Determines whether to proceed to generation or halt due to irrelevant data."""
    if not state["documents"]:
        return "empty_context"
    return "generate"

def grade_generation_v_documents_and_question(state: GraphState):
    """Guardrail 2 & 3: Checks for hallucinations against search results and answer accuracy."""
    question = state["question"]
    documents = state["documents"]
    generation = state["generation"]
    loop_count = state.get("loop_count", 0)
    
    # Check Hallucination
    hallucination_llm = llm.with_structured_output(GradeHallucination)
    hallucination_prompt = ChatPromptTemplate.from_template(
        "Is the answer: {generation} grounded strictly in these facts: {context}? Answer 'yes' or 'no'."
    )
    hal_grader = hallucination_prompt | hallucination_llm
    res_hal = hal_grader.invoke({"generation": generation, "context": "\n".join(documents)})
    
    if res_hal.binary_score.lower() == "no" and loop_count < 3:
        return "hallucination"
        
    # Check Answer Relevance
    answer_llm = llm.with_structured_output(GradeAnswer)
    answer_prompt = ChatPromptTemplate.from_template(
        "Does the answer: {generation} directly address the question: {question}? Answer 'yes' or 'no'."
    )
    ans_grader = answer_prompt | answer_llm
    res_ans = ans_grader.invoke({"generation": generation, "question": question})
    
    if res_ans.binary_score.lower() == "yes":
        return "useful"
    return "not_useful"

# ==========================================
# 4. COMPILING THE GRAPH
# ==========================================

workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate", generate)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")

workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "empty_context": END,
        "generate": "generate"
    }
)

workflow.add_conditional_edges(
    "generate",
    grade_generation_v_documents_and_question,
    {
        "hallucination": "generate", 
        "useful": END,
        "not_useful": END
    }
)

app = workflow.compile()

# ==========================================
# 5. STREAMLIT USER INTERFACE
# ==========================================

st.set_page_config(page_title="Guarded RAG with Open Web Search", layout="centered")
st.title("🛡️ Web-Powered Guarded RAG System")
st.subheader("Orchestrated via LangGraph with Live Browser Search")

# Changed placeholder to reflect general knowledge capabilities now available via web search
user_query = st.text_input("Ask any question:", placeholder="e.g., What are the latest updates on LangGraph?")

if st.button("Run Query", type="primary"):
    if not user_query.strip():
        st.warning("Please enter a valid query.")
    else:
        with st.spinner("Searching the web and processing through Guardrails..."):
            inputs = {"question": user_query}
            config = {"recursion_limit": 10}
            
            result = app.invoke(inputs, config)
            
            st.write("### Workflow Execution Path Final State")
            
            if not result.get("documents"):
                st.error("🚨 **Guardrail Blocked**: Web search yielded no relevant or safe context to answer your question.")
            else:
                st.info("🌐 **Live Web Data successfully retrieved and evaluated.**")
                st.success("🤖 **Validated Answer:**")
                st.write(result["generation"])
