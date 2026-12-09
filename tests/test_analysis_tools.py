from types import SimpleNamespace

import pandas as pd
import pytest
from langchain_core.runnables import RunnableLambda

from eda_workflow.eda_workflow import EDAWorkflow

COLUMNS = ["Transaction ID", "Item", "Quantity", "Price Per Unit", "Total Spent", "Transaction Date"]
ROWS = [
    ("T1", "coffee", 2, 2.0, 4.0, "2023-01-01"),
    ("T2", "coffee", 1, 2.0, 2.0, "2023-01-01"),
    ("T3", "tea", 3, 1.5, 4.5, "2023-01-02"),
    ("T3", "tea", 3, 1.5, 4.5, "2023-01-02"),
    ("T5", "cake", 1, 3.0, 9.0, "2023-01-04"),
    ("T6", "unknown", 2, 1.0, 2.0, "2023-02-01"),
    ("T7", "error", 1, 4.0, 4.0, "2023-02-01"),
    ("T8", "coffee", 1, 2.5, 2.5, "2023-02-02"),
]


def run(tmp_path, df):
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    workflow = EDAWorkflow(model=None)
    workflow.invoke_workflow(str(path))
    return workflow.get_results()


@pytest.fixture
def sales(tmp_path):
    return run(tmp_path, pd.DataFrame(ROWS, columns=COLUMNS))


@pytest.fixture
def plain(tmp_path):
    return run(tmp_path, pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}))


def test_results_hold_plain_python_numbers(sales):
    assert "np." not in str(sales)


def test_validity_counts_duplicates_ids_and_totals(sales):
    v = sales["check_validity"]
    assert v["duplicate_rows"] == 1
    assert v["id_column"]["column"] == "Transaction ID"
    assert v["id_column"]["distinct_ids"] == 7
    assert v["id_column"]["rows_with_repeated_id"] == 2
    assert v["id_column"]["most_repeated_ids"] == {"T3": 2}
    assert v["total_check"]["total_mismatch_rows"] == 1
    assert "placeholder_values" not in v


def test_missingness_counts_placeholders_next_to_blanks(sales):
    m = sales["analyze_missingness"]
    assert m["missing_count"]["Item"] == 0
    assert m["placeholder_values"] == {"Item": {"unknown": 1, "error": 1}}


def test_missingness_counts_placeholder_text_in_a_number_column(tmp_path):
    df = pd.DataFrame({"Quantity": ["1", "ERROR", "2"], "x": [1, 2, 3]})
    m = run(tmp_path, df)["analyze_missingness"]
    assert m["placeholder_values"] == {"Quantity": {"error": 1}}


def test_validity_skips_what_it_cannot_find(plain):
    v = plain["check_validity"]
    assert "id_column" not in v
    assert "total_check" not in v
    assert len(v["skipped"]) == 2


def test_time_coverage_reports_range_gaps_and_busiest_days(sales):
    t = sales["analyze_time_coverage"]
    assert t["date_column"] == "Transaction Date"
    assert (t["first_date"], t["last_date"]) == ("2023-01-01", "2023-02-02")
    assert t["days_in_range"] == 33
    assert t["days_with_rows"] == 5
    assert t["days_without_rows"] == 28
    assert t["first_days_without_rows"][0] == "2023-01-03"
    assert list(t["busiest_days"].items())[0] == ("2023-01-01", 2)


def test_time_coverage_rows_per_day_spread(sales):
    # Rows on the 5 dated days: 2, 2, 1, 2, 1
    spread = sales["analyze_time_coverage"]["rows_per_day"]
    assert list(spread) == ["min", "p10", "p25", "p50(median)", "p75", "p90", "max"]
    assert spread == {"min": 1, "p10": 1.0, "p25": 1.0, "p50(median)": 2.0, "p75": 2.0, "p90": 2.0, "max": 2}


def test_time_coverage_counts_dates_that_do_not_parse(tmp_path):
    df = pd.DataFrame({"Date": ["2023-01-01", "unknown", "2023-01-02"], "x": [1, 2, 3]})
    t = run(tmp_path, df)["analyze_time_coverage"]
    assert t["rows_without_valid_date"] == 1
    assert t["days_with_rows"] == 2


def test_time_coverage_reads_dates_written_in_several_styles(tmp_path):
    df = pd.DataFrame({"Date": ["2023-01-05", "2023-01-06", "01/07/2023", "Jan 8, 2023"], "x": [1, 2, 3, 4]})
    t = run(tmp_path, df)["analyze_time_coverage"]
    assert t["rows_without_valid_date"] == 0
    assert t["first_date"] == "2023-01-05"
    assert t["last_date"] == "2023-01-08"


def test_time_coverage_skips_without_a_date_column(plain):
    assert "skipped" in plain["analyze_time_coverage"]


def date_columns_used(results):
    return results["analyze_time_coverage"].get("date_column"), results["compute_aggregates"]["columns_used"].get("date")


def test_date_column_found_by_its_values(tmp_path):
    df = pd.DataFrame({
        "name": ["Ana", "Ben", "Cal"],
        "code": ["T001", "T002", "T003"],
        "salary": ["$52,000", "$61,500", "$48,250"],
        "discount": ["10%", "15%", "5%"],
        "joined": ["2024-01-15", "2023-11-02", "2022-06-30"],
    })
    assert date_columns_used(run(tmp_path, df)) == ("joined", "joined")


def test_first_column_of_dates_is_used(tmp_path):
    df = pd.DataFrame({
        "joined": ["2024-01-15", "2023-11-02", "2022-06-30"],
        "signup": ["01/11/2024", "03/04/2024", "02/05/2024"],
    })
    assert date_columns_used(run(tmp_path, df)) == ("joined", "joined")


def test_number_strings_are_not_dates(tmp_path):
    # pandas parses "2021" as 2021-01-01; "unknown" keeps the column as text
    df = pd.DataFrame({"batch": ["2021", "2022", "2023", "2024", "2025", "unknown"], "x": range(6)})
    t = run(tmp_path, df)["analyze_time_coverage"]
    assert "date_column" not in t
    assert "skipped" in t


def test_date_named_column_wins_over_date_values(tmp_path):
    df = pd.DataFrame({
        "joined": ["2024-01-15", "2023-11-02", "2022-06-30"],
        "Order Date": ["2024-02-01", "2024-02-02", "2024-02-03"],
    })
    assert date_columns_used(run(tmp_path, df)) == ("Order Date", "Order Date")


def test_aggregates_overall_medians(sales):
    overall = sales["compute_aggregates"]["overall"]
    assert overall == {
        "transactions": 8,
        "median_quantity": 1.5,
        "median_price_per_unit": 2.0,
        "median_total_spent": 4.0,
    }


def test_aggregates_by_item_sorted_by_transactions(sales):
    by_item = sales["compute_aggregates"]["by_item"]
    assert list(by_item)[0] == "coffee"
    assert by_item["coffee"] == {
        "transactions": 3,
        "avg_quantity": 1.33,
        "avg_price_per_unit": 2.17,
        "avg_total_spent": 2.83,
    }


def test_aggregates_by_month_and_top_items(sales):
    agg = sales["compute_aggregates"]
    assert agg["by_month"]["2023-01"] == {
        "transactions": 5,
        "items_sold": 10,
        "avg_price_per_unit": 2.0,
        "total_spent": 24.0,
    }
    assert agg["top_items_by_month"]["2023-01"]["coffee"] == 2
    assert agg["top_items_by_month"]["2023-02"]["coffee"] == 1


def test_aggregates_skip_entirely_without_sales_columns(plain):
    assert plain["compute_aggregates"] == {"skipped": ["No sales columns (item, quantity, price, total, or date)"]}


class FakeModel:
    """Stands in for the LLM: records each prompt and returns a fixed answer."""

    def __init__(self):
        self.prompts = []

    def with_structured_output(self, schema):
        def answer(prompt_value):
            self.prompts.append(prompt_value.to_string())
            return SimpleNamespace(observations=["ok"], summary="ok", recommendations=["ok"])

        return RunnableLambda(answer)


def test_skip_notes_never_reach_the_llm(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).to_csv(path, index=False)
    model = FakeModel()
    workflow = EDAWorkflow(model=model)
    workflow.invoke_workflow(str(path))
    observations = workflow.get_observations()
    for step in ["analyze_time_coverage", "compute_aggregates", "analyze_relationships"]:
        assert observations[step] == ["Skipped: this step doesn't apply to this data."]
    assert observations["check_validity"] == ["ok"]
    assert not any("'skipped'" in prompt for prompt in model.prompts)


def test_relationships_correlations_and_prices_per_item(sales):
    r = sales["analyze_relationships"]
    assert len(r["numeric_correlations"]) == 3
    assert all(" ~ " in pair for pair in r["numeric_correlations"])
    assert r["distinct_prices_per_item"]["coffee"] == 2
    assert r["items_with_several_prices"] == {"coffee": [2.0, 2.5]}
    assert "unknown" not in r["distinct_prices_per_item"]
    assert "error" not in r["distinct_prices_per_item"]


def test_relationships_skip_with_one_numeric_column_and_no_item(plain):
    r = plain["analyze_relationships"]
    assert "numeric_correlations" not in r
    assert len(r["skipped"]) == 2
