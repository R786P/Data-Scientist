"""Behavioural tests for the offline analysis agent in ``core.agent``.

Everything here runs without network access or an LLM key. The agent falls
back to its deterministic pandas/matplotlib code paths, which is exactly what
the free/guest experience uses.
"""

import glob
import os

import pytest

from core.agent import DataScienceAgent
from core.paths import temp_path

_PLOT_PATTERNS = ("plot_*.png", "plot.png", "dashboard.png")
_EXPORT_NAMES = (
    "analysis_report.xlsx",
    "analysis_report.csv",
    "analysis_report.html",
)


@pytest.fixture(autouse=True)
def _cleanup_generated_files():
    yield
    for pattern in _PLOT_PATTERNS:
        for path in glob.glob(temp_path(pattern)):
            try:
                os.remove(path)
            except OSError:
                pass
    for name in _EXPORT_NAMES:
        try:
            os.remove(temp_path(name))
        except OSError:
            pass


@pytest.fixture()
def dataset(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text(
        "name,region, amount ,quantity,visits\n"
        "A,North,100,1,10\n"
        "B,South,200,2,20\n"
        "C,East,300,3,30\n"
        "D,West,400,4,40\n"
        "E,Central,500,5,50\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture()
def agent(dataset):
    instance = DataScienceAgent()
    result = instance.load_data(str(dataset))
    assert "Loaded 5 rows" in result
    return instance


def test_load_data_detects_columns_and_strips_whitespace(agent):
    assert agent.available_columns == ["name", "region", "amount", "quantity", "visits"]
    assert agent.numeric_columns == ["amount", "quantity", "visits"]
    assert agent.categorical_columns == ["name", "region"]
    assert agent.df is not None
    assert len(agent.df) == 5


def test_load_data_missing_file_returns_error(tmp_path):
    assert "Error loading" in DataScienceAgent().load_data(str(tmp_path / "nope.csv"))


def test_find_column_is_case_insensitive(agent):
    assert agent.find_column("AMOUNT") == "amount"
    assert agent.find_column("amount") == "amount"
    assert agent.find_column("does-not-exist") is None


def test_find_column_without_data_returns_none():
    assert DataScienceAgent().find_column("amount") is None


def test_column_suggestions_without_data():
    assert DataScienceAgent().get_column_suggestions() == "⚠️ No data loaded"


def test_column_suggestions_lists_columns(agent):
    text = agent.get_column_suggestions()
    assert "Available Columns" in text
    assert "amount" in text
    assert "Numeric Columns" in text
    assert "Text Columns" in text


def test_recommend_chart_without_data():
    assert DataScienceAgent().recommend_chart() == "⚠️ Load data first"


def test_recommend_chart_lists_options(agent):
    text = agent.recommend_chart()
    assert "Bar Chart" in text
    assert "Histogram" in text
    assert "Scatter Plot" in text


def test_generate_plot_without_data():
    assert DataScienceAgent().generate_plot() == "⚠️ Pehle file upload karo!"


@pytest.mark.parametrize(
    "plot_type,column",
    [
        ("bar", "region"),
        ("bar", "amount"),
        ("histogram", "amount"),
        ("line", None),
        ("pie", None),
        ("scatter", None),
        ("box", None),
    ],
)
def test_generate_plot_creates_image(agent, plot_type, column):
    result = agent.generate_plot(plot_type=plot_type, column=column)
    assert result.startswith("✅")
    assert os.path.exists(temp_path("plot.png"))
    assert os.path.getsize(temp_path("plot.png")) > 0


def test_generate_dashboard_creates_image(agent):
    result = agent.generate_dashboard()
    assert result.startswith("✅")
    assert os.path.exists(temp_path("dashboard.png"))
    assert os.path.getsize(temp_path("dashboard.png")) > 0


def test_generate_dashboard_without_data():
    assert DataScienceAgent().generate_dashboard() == "⚠️ Load data first"


def test_kpi_cards_show_totals(agent):
    text = agent.get_kpi_cards()
    assert "Total Records:** 5" in text
    assert "Total amount:** 1,500.00" in text
    assert "Avg amount:** 300.00" in text
    assert "Missing Values:** 0" in text


def test_kpi_cards_without_data():
    assert DataScienceAgent().get_kpi_cards() == "⚠️ Load data first"


def test_export_to_excel(agent):
    assert agent.export_to_excel().startswith("✅")
    assert os.path.getsize(temp_path("analysis_report.xlsx")) > 0


def test_export_to_csv(agent):
    assert agent.export_to_csv().startswith("✅")
    with open(temp_path("analysis_report.csv"), encoding="utf-8-sig") as handle:
        assert "amount" in handle.read()


def test_export_to_html(agent):
    assert agent.export_to_html().startswith("✅")
    with open(temp_path("analysis_report.html"), encoding="utf-8") as handle:
        assert "Data Analysis Report" in handle.read()


@pytest.mark.parametrize(
    "method",
    ["export_to_excel", "export_to_csv", "export_to_html"],
)
def test_exports_without_data(method):
    assert getattr(DataScienceAgent(), method)() == "⚠️ Load data first"


def test_query_greeting(agent):
    assert "Hello!" in agent.query("hi")


def test_query_help(agent):
    assert "Natural Language Commands" in agent.query("help")


def test_query_dashboard(agent):
    assert agent.query("show dashboard").startswith("✅")


def test_query_kpi(agent):
    assert "Total Records" in agent.query("kpi")


@pytest.mark.parametrize(
    "query,expected",
    [
        ("excel", "Excel ready"),
        ("csv", "CSV ready"),
        ("html", "HTML ready"),
        ("recommend chart", "Recommended Charts"),
    ],
)
def test_query_export_and_recommend(agent, query, expected):
    assert expected in agent.query(query)


@pytest.mark.parametrize(
    "query,expected",
    [
        ("line chart", "Line Chart ready"),
        ("pie chart", "Pie Chart ready"),
        ("box plot", "Box Chart ready"),
        ("bar chart amount", "Bar Chart ready"),
        ("histogram amount", "Histogram Chart ready"),
        ("scatter plot", "Scatter Chart ready"),
    ],
)
def test_query_chart_commands(agent, query, expected):
    assert expected in agent.query(query)


@pytest.mark.parametrize(
    "query,expected",
    [
        ("total amount", "Total amount:** 1,500.00"),
        ("average amount", "Average amount:** 300.00"),
        ("max amount", "Max amount:** 500.00"),
        ("min amount", "Min amount:** 100.00"),
        ("top 3 region", "Top 3 region"),
        ("top 3 amount", "Top 3 by amount"),
        ("group by region", "region vs amount"),
    ],
)
def test_query_data_commands(agent, query, expected):
    assert expected in agent.query(query)


def test_query_unrecognized_command(agent):
    assert "Command not recognized" in agent.query("make me a sandwich")


def test_query_runs_python_code(agent):
    assert "1500" in agent.query("df['amount'].sum()")


def test_execute_python_code_success(agent):
    assert "2" in agent.execute_python_code("1 + 1")


def test_execute_python_code_reports_error(agent):
    result = agent.execute_python_code("df['missing'].sum()")
    assert "Code Error" in result
    assert "Available Columns" in result


def test_conversational_query_without_api_key(agent):
    assert "GROQ_API_KEY required" in agent.conversational_query("hello")


def test_show_correlations_finds_pairs(agent):
    assert "Strong correlations" in agent.show_correlations()


def test_show_correlations_requires_two_numeric_columns(tmp_path):
    path = tmp_path / "single.csv"
    path.write_text("name,value\nA,1\nB,2\nC,3\n", encoding="utf-8")
    instance = DataScienceAgent()
    instance.load_data(str(path))
    assert "Need min 2 numeric columns" in instance.show_correlations()


def test_predict_trend_uses_ml_forecast(agent):
    assert "ML Forecast" in agent.predict_trend("amount")


def test_predict_trend_without_data():
    assert DataScienceAgent().predict_trend() == "⚠️ Load data first"


def test_segment_customers(agent):
    assert "Segment" in agent.segment_customers()


def test_detect_outliers_finds_extreme_value(tmp_path):
    path = tmp_path / "outliers.csv"
    path.write_text("value\n1\n1\n1\n1\n100\n", encoding="utf-8")
    instance = DataScienceAgent()
    instance.load_data(str(path))
    assert "Outliers" in instance.detect_outliers("value")


def test_detect_outliers_clean_data(agent):
    assert "No outliers" in agent.detect_outliers("amount")
