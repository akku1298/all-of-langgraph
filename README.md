# LangGraph Learning Repository

A hands-on collection of Jupyter notebooks for learning **LangGraph** — the framework for building stateful, multi-step AI applications with LLMs.

Each notebook focuses on one core LangGraph concept, from a minimal single-node graph to conditional routing, persistence, tool calling, and human-in-the-loop approval. All examples use Google Gemini through `langchain-google-genai`.

---

## What is LangGraph?

LangGraph lets you model an AI application as a **graph**:

- **State** — a shared data object (usually a `TypedDict`) passed between steps.
- **Nodes** — Python functions that read the state and return updates.
- **Edges** — control flow: fixed (`START → node → END`) or conditional (`add_conditional_edges`).
- **Checkpointers** — save graph state so conversations can persist and resume.
- **Interrupts** — pause execution and wait for a human decision.

This repository demonstrates each of these ideas with small, runnable examples.

---

## Notebooks

| Notebook | What it demonstrates |
| --- | --- |
| [simplellm.ipynb](simplellm.ipynb) | The "hello world" of LangGraph: a single node that sends a question to Gemini and returns the answer. |
| [bmi_ipynb.ipynb](bmi_ipynb.ipynb) | A deterministic graph with no LLM: calculate BMI, then label the result. Good for understanding state flow. |
| [promptchaining.ipynb](promptchaining.ipynb) | Prompt chaining: generate a blog outline, then use it to write the full blog post. |
| [basic_chatbot.ipynb](basic_chatbot.ipynb) | A chatbot using message state and the `add_messages` reducer. |
| [Persistence.ipynb](Persistence.ipynb) | Checkpointing with `InMemorySaver`, `thread_id`, `get_state()`, and `get_state_history()`. |
| [conditional_workflow.ipynb](conditional_workflow.ipynb) | Structured-output sentiment analysis with conditional edges. Positive reviews get a simple reply; negative reviews go through issue diagnosis. |
| [iterator_workflow.ipynb](iterator_workflow.ipynb) | A generate → evaluate → optimize loop that keeps improving a tweet until it is approved or the iteration limit is reached. |
| [hitl.ipynb](hitl.ipynb) | Human-in-the-loop approval using `interrupt()` and `Command(resume=...)`. Requires interactive input. |
| [tools.ipynb](tools.ipynb) | Tool calling with a calculator and DuckDuckGo search, using `ToolNode` and `tools_condition`. |
| [UPSC_essay_workflow.ipynb](UPSC_essay_workflow.ipynb) | Parallel fan-out evaluation of an essay (language, analysis, clarity), followed by aggregated feedback and an average score. |

A good learning order is the order listed above: start with `simplellm.ipynb` and `bmi_ipynb.ipynb`, then move through chaining, chat state, persistence, conditional routing, loops, human approval, and tools.

---

## Getting Started

### Prerequisites

- **Python 3.10+** (the included `myenv` was created with Python 3.13)
- A **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/app/apikey)
- **Jupyter** — via VS Code's Jupyter extension or `jupyter notebook`

### 1. Open the project

If you downloaded this folder, open a terminal in the project root:

```powershell
cd "C:\Users\Akansha Srivastav\OneDrive\Desktop\LangGraph"
```

### 2. Activate the virtual environment

Windows PowerShell:

```powershell
.\myenv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
myenv\Scripts\activate.bat
```

macOS / Linux:

```bash
source myenv/bin/activate
```

If you need to create the environment from scratch:

```bash
python -m venv myenv
```

### 3. Install the dependencies

```bash
python -m pip install --upgrade pip
pip install langgraph langchain-google-genai langchain-community ddgs python-dotenv ipykernel
```

Optionally install Jupyter to run notebooks in the browser:

```bash
pip install notebook
```

### 4. Add your API key

Create a file named `.env` in the project root:

```env
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

`langchain-google-genai` accepts either `GOOGLE_API_KEY` (preferred) or `GEMINI_API_KEY`.

> **Note:** The current local `.env` uses the variable name `GOOGLE_GEMINI_KEY`. If your notebooks cannot find the key, rename it to `GOOGLE_API_KEY` or `GEMINI_API_KEY`. Do not paste the key directly into a notebook or commit it.

### 5. Run a notebook

**In VS Code:**

1. Open any `.ipynb` file.
2. Click **Select Kernel** in the top-right corner.
3. Choose the Python interpreter from `myenv` (`.\.myenv\Scripts\python.exe`).
4. Run the cells from top to bottom, or click **Run All**.

**In the browser:**

```bash
jupyter notebook
```

Then open a notebook from the file browser.

---

## How the Examples Work

Most notebooks follow the same pattern:

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Define the shared state
class State(TypedDict):
    question: str
    answer: str

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# 2. Define a node (state in, partial update out)
def answer_question(state: State):
    response = model.invoke(state["question"])
    return {"answer": response.content}

# 3. Build and compile the graph
graph = StateGraph(State)
graph.add_node("answer_question", answer_question)
graph.add_edge(START, "answer_question")
graph.add_edge("answer_question", END)

app = graph.compile()

# 4. Run it
result = app.invoke({"question": "What is LangGraph?"})
print(result["answer"])
```

Key ideas to watch for across the notebooks:

- **Reducers** — `Annotated[list, add_messages]` and `Annotated[list, operator.add]` append to state instead of overwriting it.
- **Conditional edges** — routing functions return a key that decides which node runs next.
- **Loops** — conditional edges can send the graph back to an earlier node, with a counter or max-iteration limit to stop.
- **Persistence** — compile with a checkpointer and pass a `thread_id` in `config` to keep separate conversation histories.
- **Human approval** — `interrupt()` pauses the graph; resume it with `Command(resume=...)`.
- **Tools** — bind tools to the LLM, then let `ToolNode` execute the requested calls and loop back to the model.

---

## Notes and Troubleshooting

- **Model name** — notebooks use `gemini-3.5-flash-lite`. If that model is unavailable for your API key, replace it with any Gemini model you have access to.
- **Interactive notebooks** — `hitl.ipynb` calls `input()`, so run it in an interactive Jupyter environment; it will not work in a non-interactive "Run All".
- **In-memory state** — `Persistence.ipynb` and `hitl.ipynb` use `InMemorySaver`; state is lost when the kernel restarts. Swap in a database-backed checkpointer for real persistence.
- **Internet access** — `tools.ipynb` uses DuckDuckGo search and needs a working internet connection.
- **API errors** — make sure the `.env` file is in the project root and that the kernel was restarted after changing it.
- **Notebook output** — outputs are saved in the `.ipynb` files. Clear them before committing if you prefer a clean diff.

---

## Security

- `.env` and the `myenv/` virtual environment are excluded by `.gitignore` — never commit them.
- If an API key is ever pushed to a public repository, revoke it immediately in Google AI Studio and create a new one.
- Keep secrets in `.env` (or your environment) and load them with `load_dotenv()`.

---

## License

This repository is intended for personal learning and experimentation. Feel free to adapt the examples for your own projects.
