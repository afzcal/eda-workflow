# EDA Workflow

An AI-powered exploratory data analysis workflow that performs consistent, first-pass analysis of datasets using LangChain and LangGraph. The workflow runs a fixed set of analysis tools, uses an LLM to extract observations after each step, and synthesizes findings into a summary with actionable recommendations.

## How It Works

The workflow follows a sequential process:
1. **Analyze**: Runs a fixed set of predefined analysis tools on the dataset
2. **Observe**: After each tool, the LLM extracts concise observations from the results
3. **Synthesize**: Once all tools have run, the LLM summarizes findings and provides actionable recommendations

This approach combines deterministic pandas-based analysis with LLM-powered interpretation.

## Analysis Tools

The workflow runs six tools in this order. The first two came with the course; we added the other four. After each tool, the LLM writes 1-3 observations about its results.

| Tool | What it looks for | Why we chose it |
|---|---|---|
| Profile (`profile_dataset`) | Rows, columns, data types, and summary statistics | Course baseline: what the table holds |
| Missingness (`analyze_missingness`) | Blank cells per column; placeholder text such as "unknown" or "error", each kind counted on its own (we added this); and how many rows are complete | Course baseline: what's absent. A placeholder fills a cell without giving a value, so it's counted here, once |
| Validity checks (`check_validity`) | Repeated rows; repeated IDs (how many are distinct, and the 5 most repeated); rows where total spent isn't quantity × price (within 0.01) | A cell can be filled in and still be wrong |
| Time coverage (`analyze_time_coverage`) | First and last date, days with no rows, rows per day (min, p10, p25, p50, p75, p90, and max), the 5 busiest and 5 quietest days, and days above 3 times the median | Gaps and spikes in the dates change what any trend means |
| Aggregates (`compute_aggregates`) | Overall median quantity, price per unit, and total spent; by item (top 10 by transactions); by month; and monthly transactions for the top 5 items | How sales split by item and by month (see the note below) |
| Relationships (`analyze_relationships`) | Correlations between numeric columns, and items sold at more than one price (placeholder items such as "error" left out, since they stand for several real items) | Which numbers move together, and whether each item sells at one price |

**Aggregates is built for sales data.** It assumes transaction data: an item column, quantity, price per unit, total spent, and a date. It's how we chose to break down the cafe sales, not a general way to aggregate any dataset. Other kinds of data would need their own breakdown.

**Columns are found by name.** Each tool finds the columns it needs by words in their names: ID (`id`), item (`item`, `product`, `category`), quantity (`quantity`, `qty`, `units`), price (`price`), total (`total`, `spent`, `amount`, `revenue`), and date (`date`, `time`, `datetime`, `timestamp`). When a column isn't found, the tool skips that part and lists it under `skipped`. The skip notes are printed but not sent to the LLM, so it doesn't treat a check that doesn't apply as a problem in the data. When no column is named like a date, the date column is the first text column where over 80% of the non-blank values parse as dates, so a date column named `joined` is found too. Plain numbers such as `2023` don't count as dates, because pandas would read them as years.

## Setup

### Prerequisites

- **Python 3.10 or 3.11**
- **Poetry** (dependency manager)
- **OpenAI API Key**

### Installation Steps

1. **Install Poetry** (if not already installed):
   
   **Windows (PowerShell)**:
   ```powershell
   (Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | py -
   ```
   
   **macOS/Linux**:
   ```bash
   curl -sSL https://install.python-poetry.org | python3 -
   ```
   
   After installation, restart your terminal. If `poetry` command is not found:
   - **Windows**: Add `%APPDATA%\Python\Scripts` to your system PATH
   - **macOS/Linux**: Add `export PATH="$HOME/.local/bin:$PATH"` to your `~/.bashrc` or `~/.zshrc`

2. **Install dependencies**:
   ```bash
   poetry install
   ```
   
   This will install all dependencies with the exact versions specified in `poetry.lock`, ensuring consistency across all environments.

3. **Set up your OpenAI API key**:
   
   **Windows**:
   ```powershell
   copy .env.example .env
   ```
   
   **macOS/Linux**:
   ```bash
   cp .env.example .env
   ```
   
   Then edit `.env` and add your OpenAI API key:
   ```
   OPENAI_API_KEY=sk-your-key-here
   ```

### Multiple Python Versions?

If you have multiple Python versions installed and want to use a specific one:

```bash
# Tell Poetry which Python to use
poetry env use python3.11  # or python3.10

# Then install dependencies
poetry install
```

Poetry will create a virtual environment with your chosen Python version.

## Usage

### Python API

```python
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from eda_workflow.eda_workflow import EDAWorkflow

load_dotenv()

# Initialize the workflow with an LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
workflow = EDAWorkflow(model=llm)

# Run analysis on a dataset
workflow.invoke_workflow("data/cafe_sales.csv")

# Retrieve results
summary = workflow.get_summary()              # str
recommendations = workflow.get_recommendations()  # list[str]
observations = workflow.get_observations()    # dict[str, list[str]]
results = workflow.get_results()              # dict
```

### Running the Example

```bash
poetry run python example_usage.py
```

This runs a full analysis on the sample dataset and prints the results for each step.

Output of a run on the sample cafe data (2026-12-08, `gpt-4o-mini`):

![Example run on the cafe data](docs/example_run_cafe.png)

To run it on another CSV, pass its path:

```bash
poetry run python example_usage.py path/to/your_data.csv
```

The aggregates breakdowns print as tables of their first 5 rows; the LLM gets all the rows.

### Running the Tests

```bash
poetry run pytest
```

The tests run the workflow on small made-up CSVs without calling the LLM (`EDAWorkflow(model=None)`). One uses a stand-in model to check that skip notes never reach the prompt.

## Project Structure

```
eda-agent/
├── data/
│   └── cafe_sales.csv             # Sample dataset
├── docs/
│   └── example_run_cafe.png       # Output of a run on the sample data
├── eda_workflow/
│   ├── __init__.py
│   ├── eda_workflow.py             # Main workflow class and graph
│   └── prompts/                   # LLM prompt templates
│       ├── extract_observations_system.txt
│       ├── extract_observations_human.txt
│       ├── synthesize_findings_system.txt
│       └── synthesize_findings_human.txt
├── tests/
│   └── test_analysis_tools.py     # Tests for the analysis tools
├── .env.example                   # Environment variable template
├── example_usage.py               # Example script
├── pyproject.toml                 # Dependencies configuration
├── poetry.lock                    # Locked dependency versions
└── README.md
```

**Important**: The `poetry.lock` file is committed to ensure all users get identical, tested dependency versions.