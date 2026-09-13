# 🛡️ RAG-GUARDRAILS

A production-grade, web-powered Retrieval-Augmented Generation (RAG) system protected by advanced verification guardrails. This application uses **LangGraph** to orchestrate an intelligent agent workflow capable of executing real-time web searches to validate, ground, and enrich model responses with live data.

---

## 🔥 Key Features

*   **Graph-Based Orchestration:** Powered by LangGraph to model the RAG pipeline as a highly reliable, stateful deterministic graph.
*   **Live Web Fallbacks:** Dynamically triggers live web browser searches when local vector knowledge bases lack fresh data.
*   **Response Guardrails:** Built-in verification logic to evaluate context relevance, check for hallucinations, and filter toxic or out-of-scope inputs.
*   **Streamlit Interactive UI:** Features a simple web interface for testing queries, tracking agent routing states, and inspecting source documents.

---

## 🏗️ How the Graph Workflow Works

Instead of relying on a linear pipeline, this system uses an agent loop orchestrated via LangGraph:

```text
[ User Input Query ]
         │
         ▼
 ┌───────────────┐
 │ Analyze Query │
 └───────┬───────┘
         │
         ├──► [ Route to Local Documents Vector Store ] ──► [ Check Grounding/Quality ] ──┐
         │                                                            │ (If Fails)       │
         │                                                            ▼                  │
         └──► [ Fallback: Execute Live Web Search ] ─────────────────────────────────────┴─► [ Synthesize Protected Response ]
```

1.  **Retrieve:** The system queries internal document states.
2.  **Evaluate Guardrails:** An evaluation layer checks if the retrieved text matches the intent of the query.
3.  **Fallback Search:** If local content is irrelevant or missing, a live web search is initiated to fetch ground-truth current facts.
4.  **Generate:** A final hallucination check ensures the generation accurately reflects the fetched contexts.

---

## 🛠️ Prerequisites

Before launching the workspace, make sure you have the following keys and components ready:

*   **Python 3.10+** installed on your machine.
*   An API key for your LLM provider (e.g., OpenAI, Anthropic, or an active local Ollama instance).
*   A search API credential (e.g., Tavily API, Serper, or Google Custom Search) to enable live browser fallbacks.

---

## ⚡ Installation & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com
cd RAG-GUARDRAILS
```

### 2. Set Up a Virtual Workspace
```bash
# On Linux/macOS
python3 -m venv venv
source venv/bin/activate

# On Windows (Command Prompt)
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install Package Dependencies
Install the orchestrator, UI components, and client tools using pip:
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the project's root folder and append your authorization access parameters:
```env
OPENAI_API_KEY="your-openai-api-key"
TAVILY_API_KEY="your-live-search-api-key"
```

---

## 🚀 Execution Guide

To launch the web interface locally, execute the primary application script:

```bash
streamlit run app1.py
```

The server configuration will run on your machine, opening the interface automatically at: `http://localhost:8501`.

---

## 📊 Core Dependencies

The implementation relies heavily on the following open-source frameworks:
*   `langgraph`: Manages multi-agent execution loops and conditional state transitions.
*   `langchain`: Core interface wrappers for text chunk splits, embeddings, and prompt chains.
*   `streamlit`: Hosts the graphical dashboard layout environment.

---

## 🛡️ License

Distributed under the **MIT License**. See `LICENSE` for details.
