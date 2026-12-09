import logging
import os
import re
import warnings
from typing import Optional, TypedDict

import pandas as pd
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

logger = logging.getLogger(__name__)
WORKFLOW_NAME = "eda_workflow"
LOG_PATH = os.path.join(os.getcwd(), "logs/")
PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts")


def load_prompt(filename: str) -> str:
    """Load a prompt template from the prompts directory."""
    prompt_path = os.path.join(PROMPTS_DIR, filename)
    with open(prompt_path, "r") as f:
        return f.read()


# Words that identify a column's role by name, matched against the words in the column name.
ID_WORDS = ["id"]
ITEM_WORDS = ["item", "product", "category"]
QUANTITY_WORDS = ["quantity", "qty", "units"]
PRICE_WORDS = ["price"]
TOTAL_WORDS = ["total", "spent", "amount", "revenue"]
DATE_WORDS = ["date", "time", "datetime", "timestamp"]

# Text that stands in for a value; each kind is counted separately.
PLACEHOLDER_TEXT = {"unknown", "error", "n/a", "na", "none", "null", "nan", "missing", "-", "?", ""}


def find_column(df: pd.DataFrame, keywords: list[str], numeric: Optional[bool] = None) -> Optional[str]:
    """Return the first column whose name contains one of the keywords as a word, or None.

    numeric=True keeps only numeric columns, numeric=False only non-numeric ones.
    """
    for col in df.columns:
        words = re.split(r"[^a-z0-9]+", str(col).lower())
        if not any(k in words for k in keywords):
            continue
        if numeric is None or numeric == pd.api.types.is_numeric_dtype(df[col]):
            return col
    return None


def find_date_column(df: pd.DataFrame) -> Optional[str]:
    """Return the first text column named like a date or, failing that, the first text
    column where over 80% of the non-blank values parse as dates, or None.

    Plain numbers don't count as dates: pandas parses "2023" as 2023-01-01.
    """
    date_col = find_column(df, DATE_WORDS, numeric=False)
    if date_col:
        return date_col
    for col in df.select_dtypes(include="object").columns:
        values = df[col].dropna()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Could not infer format", category=UserWarning)
            dates = pd.to_datetime(values, errors="coerce")
        numbers = pd.to_numeric(values, errors="coerce")
        if (dates.notna() & numbers.isna()).mean() > 0.8:
            return col
    return None


class EDAWorkflow:
    """
    Exploratory Data Analysis workflow that performs consistent, first-pass analysis of datasets.
    
    Uses a fixed set of predefined analysis tools to produce structured, tabular outputs.
    Operates sequentially and deterministically through baseline EDA steps.
    
    Parameters
    ----------
    model : LLM, optional
        Language model for synthesizing findings.
    log : bool, default=False
        Whether to save analysis results to a file.
    log_path : str, optional
        Directory for log files.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving workflow state.
    
    Attributes
    ----------
    response : dict or None
        Stores the full response after invoke_workflow() is called.
    """
    
    def __init__(
        self,
        model=None,
        log=False,
        log_path=None,
        checkpointer: Optional[object] = None
    ):
        self.model = model
        self.log = log
        self.log_path = log_path
        self.checkpointer = checkpointer
        self.response = None
        self._compiled_graph = make_eda_baseline_workflow(
            model=model,
            log=log,
            log_path=log_path,
            checkpointer=checkpointer
        )
    
    def invoke_workflow(self, filepath: str, **kwargs):
        """
        Run EDA analysis on the provided dataset.
        
        Parameters
        ----------
        filepath : str
            Path to the dataset file.
        **kwargs
            Additional arguments passed to the underlying graph invoke method.
        
        Returns
        -------
        None
            Results are stored in self.response and accessed via getter methods.
        """
        df = pd.read_csv(filepath)
        
        response = self._compiled_graph.invoke({
            "dataframe": df.to_dict(),
            "results": {},
            "observations": {},
            "current_step": "",
            "summary": "",
            "recommendations": [],
        }, **kwargs)
        
        self.response = response
        return None
    
    def get_summary(self):
        """Retrieves the analysis summary."""
        if self.response:
            return self.response.get("summary")
    
    def get_recommendations(self):
        """Retrieves the recommendations."""
        if self.response:
            return self.response.get("recommendations")
    
    def get_results(self):
        """Retrieves the full analysis results."""
        if self.response:
            return self.response.get("results")
    
    def get_observations(self):
        """Retrieves all observations from analysis steps."""
        if self.response:
            return self.response.get("observations")


def make_eda_baseline_workflow(
    model=None,
    log=False,
    log_path=None,
    checkpointer: Optional[object] = None
):
    """
    Factory function that creates a compiled LangGraph workflow for baseline EDA.
    
    Performs automated first-pass analysis with fixed analysis steps.
    
    Parameters
    ----------
    model : LLM, optional
        Language model for synthesizing findings.
    log : bool, default=False
        Whether to save analysis results to a file.
    log_path : str, optional
        Directory for log files.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving workflow state.
    
    Returns
    -------
    CompiledStateGraph
        Compiled LangGraph workflow ready to process EDA requests.
    """
    if log:
        if log_path is None:
            log_path = LOG_PATH
        if not os.path.exists(log_path):
            os.makedirs(log_path)
    
    class EDAState(TypedDict):
        dataframe: dict
        results: dict
        observations: dict[str, list[str]]
        current_step: str
        summary: str
        recommendations: list[str]
    
    def profile_dataset_node(state: EDAState):
        """Generate dataset profile with basic statistics."""
        logger.info("Profiling dataset")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        
        profile = {
            "shape": {"rows": len(df), "columns": len(df.columns)},
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "numeric_summary": (
                df[numeric_cols].describe().to_dict() if numeric_cols else {}
            ),
            "categorical_summary": {
                col: df[col].value_counts().head(10).to_dict()
                for col in categorical_cols
            },
        }
        
        results["profile_dataset"] = profile
        
        return {
            "current_step": "profile_dataset",
            "results": results,
        }
    
    def analyze_missingness_node(state: EDAState):
        """Analyze missing values in the dataset."""
        logger.info("Analyzing missingness")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        
        missing_count = df.isnull().sum().to_dict()
        missing_pct = (
            (df.isnull().sum() / len(df) * 100).round(2).to_dict()
        )
        
        high_missing = {col: pct for col, pct in missing_pct.items() if pct > 20}

        placeholders = {}
        for col in df.select_dtypes(include=["object", "category"]).columns:
            text = df[col].dropna().astype(str).str.strip().str.lower()
            found = text[text.isin(PLACEHOLDER_TEXT)].value_counts()
            if not found.empty:
                placeholders[col] = {k: int(v) for k, v in found.items()}

        missingness = {
            "total_rows": len(df),
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            "placeholder_values": placeholders,
            "high_missing_columns": high_missing,
            "complete_rows": int(df.dropna().shape[0]),
            "complete_rows_pct": (
                round(df.dropna().shape[0] / len(df) * 100, 2)
                if len(df) > 0 else 0
            ),
        }
        
        results["analyze_missingness"] = missingness
        
        return {
            "current_step": "analyze_missingness",
            "results": results,
        }
    
    def check_validity_node(state: EDAState):
        """Check repeated rows and IDs, and totals against quantity × price."""
        logger.info("Checking validity")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        skipped = []

        validity = {
            "rows": len(df),
            "duplicate_rows": int(df.duplicated().sum()),
        }

        id_col = find_column(df, ID_WORDS)
        if id_col:
            counts = df[id_col].value_counts()
            repeated = counts[counts > 1]
            validity["id_column"] = {
                "column": id_col,
                "distinct_ids": int(counts.size),
                "rows_with_repeated_id": int(repeated.sum()),
                "most_repeated_ids": {str(k): int(v) for k, v in repeated.head(5).items()},
            }
        else:
            skipped.append("ID check: no column named like an ID")

        qty = find_column(df, QUANTITY_WORDS, numeric=True)
        price = find_column(df, PRICE_WORDS, numeric=True)
        total = find_column(df, TOTAL_WORDS, numeric=True)
        if qty and price and total:
            rows = df[[qty, price, total]].dropna()
            mismatch = int(((rows[total] - rows[qty] * rows[price]).abs() > 0.01).sum())
            validity["total_check"] = {
                "rule": f"{total} = {qty} × {price}",
                "rows_checked": len(rows),
                "total_mismatch_rows": mismatch,
                "total_mismatch_pct": round(mismatch / len(rows) * 100, 2) if len(rows) else 0.0,
            }
        else:
            skipped.append("Total check: needs numeric quantity, price, and total columns")

        if skipped:
            validity["skipped"] = skipped
        results["check_validity"] = validity

        return {
            "current_step": "check_validity",
            "results": results,
        }

    def analyze_time_coverage_node(state: EDAState):
        """Check the date range, days with no rows, rows per day, and spike days."""
        logger.info("Analyzing time coverage")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})

        date_col = find_date_column(df)
        if not date_col:
            coverage = {"skipped": ["No date column, by name or by values"]}
        else:
            dates = pd.to_datetime(df[date_col], errors="coerce")
            valid = dates.dropna().dt.normalize()
            coverage = {
                "date_column": date_col,
                "rows_without_valid_date": int(dates.isna().sum()),
            }
            if valid.empty:
                coverage["skipped"] = ["No values parse as dates"]
            else:
                per_day = valid.value_counts().sort_index()
                all_days = pd.date_range(valid.min(), valid.max(), freq="D")
                missing_days = all_days.difference(per_day.index)
                median = float(per_day.median())

                def by_day(counts):
                    return {d.strftime("%Y-%m-%d"): int(c) for d, c in counts.items()}

                coverage.update({
                    "first_date": valid.min().strftime("%Y-%m-%d"),
                    "last_date": valid.max().strftime("%Y-%m-%d"),
                    "days_in_range": len(all_days),
                    "days_with_rows": int(per_day.size),
                    "days_without_rows": len(missing_days),
                    "first_days_without_rows": [d.strftime("%Y-%m-%d") for d in missing_days[:10]],
                    "rows_per_day": {
                        "min": int(per_day.min()),
                        "p10": round(float(per_day.quantile(0.10)), 2),
                        "p25": round(float(per_day.quantile(0.25)), 2),
                        "p50(median)": round(median, 2),
                        "p75": round(float(per_day.quantile(0.75)), 2),
                        "p90": round(float(per_day.quantile(0.90)), 2),
                        "max": int(per_day.max()),
                    },
                    "busiest_days": by_day(per_day.sort_values(ascending=False, kind="stable").head(5)),
                    "quietest_days": by_day(per_day.sort_values(kind="stable").head(5)),
                    "days_above_3x_median": by_day(
                        per_day[per_day > 3 * median].sort_values(ascending=False, kind="stable").head(10)
                    ),
                })

        results["analyze_time_coverage"] = coverage

        return {
            "current_step": "analyze_time_coverage",
            "results": results,
        }
    
    def compute_aggregates_node(state: EDAState):
        """Compute sales aggregates: overall, by item, and by month.

        Sales-specific: this breakdown assumes transaction data (an item column,
        quantity, price per unit, total spent, and a date). It is how we chose to
        aggregate the cafe sales data, not a general recipe; a different kind of
        dataset would need a different aggregation. Parts whose columns aren't
        found are skipped and listed.
        """
        logger.info("Computing aggregates")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        skipped = []

        item = find_column(df, ITEM_WORDS, numeric=False)
        qty = find_column(df, QUANTITY_WORDS, numeric=True)
        price = find_column(df, PRICE_WORDS, numeric=True)
        total = find_column(df, TOTAL_WORDS, numeric=True)
        date_col = find_date_column(df)

        columns_used = {"item": item, "quantity": qty, "price": price, "total": total, "date": date_col}
        aggregates = {"columns_used": {role: col for role, col in columns_used.items() if col}}
        if not aggregates["columns_used"]:
            results["compute_aggregates"] = {"skipped": ["No sales columns (item, quantity, price, total, or date)"]}
            return {"current_step": "compute_aggregates", "results": results}

        overall = {"transactions": len(df)}
        for name, col in [("median_quantity", qty), ("median_price_per_unit", price), ("median_total_spent", total)]:
            if col:
                overall[name] = round(float(df[col].median()), 2)
        aggregates["overall"] = overall

        def summarize(grouped, measures):
            table = pd.DataFrame({"transactions": grouped.size()})
            for name, col, how in measures:
                if col:
                    table[name] = grouped[col].agg(how)
            return table

        top_items = []
        if item:
            by_item = summarize(df.groupby(item), [
                ("avg_quantity", qty, "mean"),
                ("avg_price_per_unit", price, "mean"),
                ("avg_total_spent", total, "mean"),
            ]).sort_values("transactions", ascending=False, kind="stable")
            aggregates["by_item"] = by_item.head(10).round(2).to_dict(orient="index")
            top_items = list(by_item.index[:5])
        else:
            skipped.append("By item: no text column named like an item")

        if date_col:
            dates = pd.to_datetime(df[date_col], errors="coerce")
            dated = df[dates.notna()]
            month = dates[dates.notna()].dt.strftime("%Y-%m").rename("month")
            by_month = summarize(dated.groupby(month), [
                ("items_sold", qty, "sum"),
                ("avg_price_per_unit", price, "mean"),
                ("total_spent", total, "sum"),
            ])
            aggregates["by_month"] = by_month.round(2).to_dict(orient="index")
            if top_items:
                top = dated[dated[item].isin(top_items)]
                counts = pd.crosstab(month.loc[top.index], top[item]).reindex(columns=top_items, fill_value=0)
                aggregates["top_items_by_month"] = counts.to_dict(orient="index")
            if dates.isna().any():
                aggregates["rows_without_valid_date"] = int(dates.isna().sum())
        else:
            skipped.append("By month: no date column, by name or by values")

        if skipped:
            aggregates["skipped"] = skipped
        results["compute_aggregates"] = aggregates

        return {
            "current_step": "compute_aggregates",
            "results": results,
        }
    
    def analyze_relationships_node(state: EDAState):
        """Correlations between numeric columns, and the distinct prices of each item."""
        logger.info("Analyzing relationships")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        relationships = {}
        skipped = []

        id_col = find_column(df, ID_WORDS)
        numeric = [c for c in df.select_dtypes(include="number").columns if c != id_col]
        if len(numeric) >= 2:
            corr = df[numeric].corr()
            pairs = []
            for i, a in enumerate(numeric):
                for b in numeric[i + 1:]:
                    if pd.notna(corr.loc[a, b]):
                        pairs.append((f"{a} ~ {b}", round(float(corr.loc[a, b]), 2)))
            pairs.sort(key=lambda pair: abs(pair[1]), reverse=True)
            relationships["numeric_correlations"] = dict(pairs[:10])
        else:
            skipped.append("Correlations: fewer than two numeric columns")

        item = find_column(df, ITEM_WORDS, numeric=False)
        price = find_column(df, PRICE_WORDS, numeric=True)
        if item and price:
            # A placeholder item such as "error" stands for several real items, so its prices would mislead.
            named = df.dropna(subset=[item, price])
            named = named[~named[item].astype(str).str.strip().str.lower().isin(PLACEHOLDER_TEXT)]
            prices = named.groupby(item)[price].unique()
            relationships["distinct_prices_per_item"] = {str(k): len(v) for k, v in prices.items()}
            relationships["items_with_several_prices"] = {
                str(k): sorted(float(p) for p in v)[:10] for k, v in prices.items() if len(v) > 1
            }
        else:
            skipped.append("Prices per item: needs a text item column and a numeric price column")

        if skipped:
            relationships["skipped"] = skipped
        results["analyze_relationships"] = relationships

        return {
            "current_step": "analyze_relationships",
            "results": results,
        }
    
    def extract_observations_node(state: EDAState):
        """Extract observations from the latest analysis results using LLM."""
        logger.info("Extracting observations")
        
        current_step = state.get("current_step", "")
        results = state.get("results", {})
        observations = state.get("observations", {})
        
        if model is None or not current_step or current_step not in results:
            return {"observations": observations}
        
        # Skip notes are for the reader; the LLM read them as gaps in the data
        step_results = {k: v for k, v in results.get(current_step, {}).items() if k != "skipped"}
        if not step_results:
            observations[current_step] = ["Skipped: this step doesn't apply to this data."]
            return {"observations": observations}
        
        class ObservationOutput(BaseModel):
            observations: list[str] = Field(description="1-3 concise, actionable observations")
        
        observation_prompt = ChatPromptTemplate.from_messages([
            ("system", load_prompt("extract_observations_system.txt")),
            ("human", load_prompt("extract_observations_human.txt")),
        ])
        
        chain = observation_prompt | model.with_structured_output(ObservationOutput)
        response = chain.invoke({
            "step_name": current_step.replace("_", " ").title(),
            "results": str(step_results)
        })
        
        observations[current_step] = response.observations
        
        return {
            "observations": observations,
        }
    
    def synthesize_findings_node(state: EDAState):
        """Synthesize accumulated findings into summary and recommendations."""
        logger.info("Synthesizing findings")
        
        observations = state.get("observations", {})
        
        if model is None:
            return {
                "summary": "No LLM provided for synthesis",
                "recommendations": [],
            }
        
        class SynthesisOutput(BaseModel):
            summary: str = Field(description="A concise 2-3 sentence summary of key findings")
            recommendations: list[str] = Field(description="3-5 actionable recommendations")
        
        all_observations = []
        for step_name, step_obs in observations.items():
            all_observations.append(f"\n{step_name.replace('_', ' ').title()}:")
            for obs in step_obs:
                all_observations.append(f"  - {obs}")
        
        observations_text = "\n".join(all_observations)
        
        synthesis_prompt = ChatPromptTemplate.from_messages([
            ("system", load_prompt("synthesize_findings_system.txt")),
            ("human", load_prompt("synthesize_findings_human.txt")),
        ])
        
        chain = synthesis_prompt | model.with_structured_output(SynthesisOutput)
        response = chain.invoke({"observations": observations_text})
        
        return {
            "summary": response.summary,
            "recommendations": response.recommendations,
        }
    
    workflow = StateGraph(EDAState)
    
    workflow.add_node("profile_dataset", profile_dataset_node)
    workflow.add_node("extract_observations_1", extract_observations_node)
    workflow.add_node("analyze_missingness", analyze_missingness_node)
    workflow.add_node("extract_observations_2", extract_observations_node)
    workflow.add_node("check_validity", check_validity_node)
    workflow.add_node("extract_observations_3", extract_observations_node)
    workflow.add_node("analyze_time_coverage", analyze_time_coverage_node)
    workflow.add_node("extract_observations_4", extract_observations_node)
    workflow.add_node("compute_aggregates", compute_aggregates_node)
    workflow.add_node("extract_observations_5", extract_observations_node)
    workflow.add_node("analyze_relationships", analyze_relationships_node)
    workflow.add_node("extract_observations_6", extract_observations_node)
    workflow.add_node("synthesize_findings", synthesize_findings_node)
    
    workflow.set_entry_point("profile_dataset")
    
    workflow.add_edge("profile_dataset", "extract_observations_1")
    workflow.add_edge("extract_observations_1", "analyze_missingness")
    workflow.add_edge("analyze_missingness", "extract_observations_2")
    workflow.add_edge("extract_observations_2", "check_validity")
    workflow.add_edge("check_validity", "extract_observations_3")
    workflow.add_edge("extract_observations_3", "analyze_time_coverage")
    workflow.add_edge("analyze_time_coverage", "extract_observations_4")
    workflow.add_edge("extract_observations_4", "compute_aggregates")
    workflow.add_edge("compute_aggregates", "extract_observations_5")
    workflow.add_edge("extract_observations_5", "analyze_relationships")
    workflow.add_edge("analyze_relationships", "extract_observations_6")
    workflow.add_edge("extract_observations_6", "synthesize_findings")
    workflow.add_edge("synthesize_findings", END)
    
    app = workflow.compile(checkpointer=checkpointer, name=WORKFLOW_NAME)
    
    return app
