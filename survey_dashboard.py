# ============================================================
# AREA DEMOGRAPHICS DASHBOARD  (literacy, employment, child/adult data)
# Local version (VS Code) | Plotly | Gradio | Pandas
#
# Project layout:
#   Survey-Analytics-Dashboard/
#   ├── survey_dashboard.py
#   ├── requirements.txt
#   └── data/
#       └── your_survey.csv
#
# Install:  pip install -r requirements.txt
# Run:      python survey_dashboard.py
# The CSV in data/your_survey.csv loads automatically. You can also
# upload a different CSV from the dashboard at any time.
# Expected data: one row per area with columns such as Area, District,
# Total_Population, Child/Adult population, Literacy rates, Employment rate.
# Any CSV works; column names containing 'population', 'literacy',
# 'employment' or 'rate' automatically appear in the KPI panel.
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import gradio as gr

# statsmodels is only needed for the scatter-plot trendline
try:
    import statsmodels  # noqa: F401
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


# ============================================================
# 1. DATA LOADING + CLEANING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "your_survey.csv"

def read_csv_safely(path):
    """Read a CSV, trying a few common encodings."""
    last_error = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as e:
            last_error = e
    raise last_error


def clean_dataframe(df):
    """Clean the data and return (clean_df, info_dict)."""
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()

    missing_before = int(df.isnull().sum().sum())
    rows_before = len(df)

    df = df.drop_duplicates().copy()
    duplicates_removed = rows_before - len(df)

    # Clean text columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace("", pd.NA)

    # Handle missing values
    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            median = df[col].median()
            df[col] = df[col].fillna(median if pd.notna(median) else 0)
        else:
            mode = df[col].mode(dropna=True)
            fill = mode.iloc[0] if len(mode) else "Unknown"
            df[col] = df[col].fillna(fill)

    info = {
        "missing_before": missing_before,
        "duplicates_removed": duplicates_removed,
    }
    return df, info


def get_column_types(df):
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()
    return numeric_cols, categorical_cols


# ============================================================
# 2. KPI PANEL
# ============================================================

def pretty(name):
    return str(name).replace("_", " ")


def create_kpis(data, state):
    numeric_cols, categorical_cols = get_column_types(data)
    info = state["info"]

    rows = [
        ("Areas / Records (current view)", f"{len(data):,}"),
        ("Indicators (columns)", f"{len(data.columns)}"),
    ]

    highlights = []
    for col in numeric_cols:
        name = col.lower()
        if "population" in name:
            highlights.append((f"Total {pretty(col)}", f"{data[col].sum():,.0f}"))
        elif any(k in name for k in ("literacy", "employment", "enrollment", "rate")):
            highlights.append((f"Average {pretty(col)}", f"{data[col].mean():.1f}"))
    rows += highlights[:12]

    rows += [
        ("Duplicates Removed", f"{info['duplicates_removed']:,}"),
        ("Missing Values Filled", f"{info['missing_before']:,}"),
    ]

    table = "\n".join(f"| {k} | **{v}** |" for k, v in rows)
    return f"""
# Area Demographics Dashboard

| Indicator | Value |
|---|---:|
{table}
"""


# ============================================================
# 3. CHART ENGINE
# ============================================================

def message_figure(text):
    return go.Figure().update_layout(title=text)


def create_chart(data, chart_type, x_col, y_col, color_col):
    numeric_cols, _ = get_column_types(data)

    if not x_col or x_col not in data.columns:
        return message_figure("Select a valid column")

    color = color_col if color_col not in (None, "None") else None
    y_col = y_col if y_col not in (None, "None") else None

    try:
        if chart_type == "Bar Chart":
            if y_col and y_col in data.columns:
                if pd.api.types.is_numeric_dtype(data[y_col]):
                    chart_data = (
                        data.groupby(x_col, dropna=False)[y_col]
                        .mean()
                        .reset_index()
                        .sort_values(y_col, ascending=False)
                    )
                    fig = px.bar(
                        chart_data,
                        x=x_col,
                        y=y_col,
                        color=x_col,
                        title=f"Average {y_col} by {x_col}",
                    )
                else:
                    fig = px.histogram(
                        data,
                        x=x_col,
                        color=y_col,
                        barmode="group",
                        title=f"{x_col} by {y_col}",
                    )
            else:
                counts = data[x_col].value_counts().reset_index()
                counts.columns = [x_col, "Count"]
                fig = px.bar(
                    counts.head(30),
                    x=x_col,
                    y="Count",
                    color=x_col,
                    title=f"Distribution of {x_col}",
                )

        elif chart_type in ("Top 10 Ranking", "Bottom 10 Ranking"):
            if not y_col or y_col not in numeric_cols:
                return message_figure(
                    "Pick the area column as X and a numerical indicator as Y"
                )
            grouped = data.groupby(x_col, dropna=False)[y_col].mean()
            top = chart_type.startswith("Top")
            ranked = grouped.nlargest(10) if top else grouped.nsmallest(10)
            ranked = ranked.reset_index().sort_values(y_col, ascending=top)
            fig = px.bar(
                ranked,
                x=y_col,
                y=x_col,
                orientation="h",
                color=y_col,
                color_continuous_scale="Viridis",
                title=f"{'Top' if top else 'Bottom'} 10 by {pretty(y_col)}",
            )

        elif chart_type == "Pie Chart":
            counts = data[x_col].value_counts().reset_index()
            counts.columns = [x_col, "Count"]
            fig = px.pie(
                counts.head(20),
                names=x_col,
                values="Count",
                hole=0.4,
                title=f"Distribution of {x_col}",
            )

        elif chart_type == "Histogram":
            if x_col not in numeric_cols:
                return message_figure("Select a numerical column for Histogram")
            fig = px.histogram(
                data,
                x=x_col,
                marginal="box",
                nbins=30,
                title=f"Distribution of {x_col}",
            )

        elif chart_type == "Box Plot":
            if x_col not in numeric_cols:
                return message_figure("Select a numerical column")
            fig = px.box(
                data,
                x=color,
                y=x_col,
                title=f"Box Plot: {x_col}",
            )

        elif chart_type == "Scatter Plot":
            if not y_col or y_col not in numeric_cols or x_col not in numeric_cols:
                return message_figure("Select two numerical columns")
            fig = px.scatter(
                data,
                x=x_col,
                y=y_col,
                color=color,
                trendline="ols" if (HAS_STATSMODELS and len(data) >= 3) else None,
                title=f"{x_col} vs {y_col}",
            )

        elif chart_type == "Line Chart":
            if not y_col or y_col not in numeric_cols or x_col not in numeric_cols:
                return message_figure("Line Chart requires two numerical columns")
            fig = px.line(
                data.sort_values(x_col),
                x=x_col,
                y=y_col,
                color=color,
                title=f"{y_col} vs {x_col}",
            )

        elif chart_type == "Correlation Heatmap":
            if len(numeric_cols) < 2:
                return message_figure("Need at least two numerical columns")
            corr = data[numeric_cols].corr()
            fig = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                title="Correlation Heatmap",
            )

        else:
            fig = go.Figure()

        fig.update_layout(template="plotly_white", height=550, title_x=0.5)
        return fig

    except Exception as e:
        return message_figure(f"Unable to generate chart: {e}")


# ============================================================
# 4. FILTERING
# ============================================================

def filter_data(data, filter_col, filter_value):
    result = data.copy()
    filter_value = (filter_value or "").strip()

    if filter_col not in (None, "None") and filter_col in result.columns and filter_value:
        result = result[
            result[filter_col]
            .astype(str)
            .str.contains(filter_value, case=False, na=False, regex=False)
        ]
    return result


# ============================================================
# 5. GRADIO CALLBACKS
# ============================================================

EMPTY_TABLE = pd.DataFrame()


def load_path(path, source_label=""):
    """Read + clean a CSV and return the values for the state and dropdowns."""
    no_change = gr.update()

    try:
        raw = read_csv_safely(path)
    except Exception as e:
        return (None, no_change, no_change, no_change, no_change,
                f"## Could not read the file\n\n`{e}`")

    df, info = clean_dataframe(raw)
    all_cols = df.columns.tolist()

    if not all_cols:
        return (None, no_change, no_change, no_change, no_change,
                "## The CSV has no columns.")

    state = {"df": df, "info": info}

    return (
        state,
        gr.update(choices=all_cols, value=all_cols[0]),
        gr.update(choices=["None"] + all_cols, value="None"),
        gr.update(choices=["None"] + all_cols, value="None"),
        gr.update(choices=["None"] + all_cols, value="None"),
        f"## Loaded {source_label}**{len(df):,}** rows and **{len(all_cols)}** columns. "
        f"Pick options and click **Generate Dashboard**.",
    )


def load_file(file):
    """Called when a CSV is uploaded."""
    if file is None:
        no_change = gr.update()
        return (None, no_change, no_change, no_change, no_change,
                "## Upload a CSV file to begin.")

    # Gradio returns a path string (v4+) or a tempfile object (older versions)
    path = file if isinstance(file, str) else file.name
    return load_path(path)


def load_default():
    """Called when the page opens: load data/your_survey.csv if it exists."""
    if DEFAULT_DATA_PATH.exists():
        return load_path(DEFAULT_DATA_PATH, source_label="`data/your_survey.csv`: ")

    no_change = gr.update()
    return (None, no_change, no_change, no_change, no_change,
            "## Upload a CSV file to begin.\n\n"
            "_Tip: put your file at `data/your_survey.csv` to load it automatically._")


def update_dashboard(state, chart_type, x_col, y_col, color_col,
                     filter_col, filter_value):
    if not state:
        return ("## Upload a CSV file first.",
                message_figure("No data loaded"),
                EMPTY_TABLE)

    df = state["df"]
    filtered = filter_data(df, filter_col, filter_value)

    if filtered.empty:
        return ("## No matching records found.",
                message_figure("No data available"),
                filtered)

    kpis = create_kpis(filtered, state)
    chart = create_chart(filtered, chart_type, x_col, y_col, color_col)
    return kpis, chart, filtered.head(1000)


# ============================================================
# 6. BUILD THE DASHBOARD
# ============================================================

CHART_TYPES = [
    "Bar Chart",
    "Top 10 Ranking",
    "Bottom 10 Ranking",
    "Pie Chart",
    "Histogram",
    "Box Plot",
    "Scatter Plot",
    "Line Chart",
    "Correlation Heatmap",
]

with gr.Blocks(theme=gr.themes.Soft(), title="Area Demographics Dashboard") as dashboard:

    data_state = gr.State(None)

    gr.Markdown(
        """
# AREA DEMOGRAPHICS DASHBOARD
### Literacy, Employment and Population Indicators
Explore your area data, or upload a different CSV.
"""
    )

    file_input = gr.File(
        label="Upload CSV",
        file_types=[".csv"],
        type="filepath",
    )

    with gr.Row():
        chart_type = gr.Dropdown(CHART_TYPES, value="Bar Chart", label="Chart Type")
        filter_col = gr.Dropdown(["None"], value="None", label="Filter Column")
        filter_value = gr.Textbox(label="Filter Value", placeholder="Type a response...")

    with gr.Row():
        x_col = gr.Dropdown([], label="X Axis / Main Column")
        y_col = gr.Dropdown(["None"], value="None", label="Y Axis / Secondary Column")
        color_col = gr.Dropdown(["None"], value="None", label="Group / Color By")

    generate_btn = gr.Button("Generate Dashboard", variant="primary")

    kpi_output = gr.Markdown("## Upload a CSV file to begin.")
    chart_output = gr.Plot()

    gr.Markdown("## Dataset Preview")
    table_output = gr.Dataframe(interactive=False, wrap=True)

    dashboard_inputs = [
        data_state, chart_type, x_col, y_col, color_col, filter_col, filter_value,
    ]
    dashboard_outputs = [kpi_output, chart_output, table_output]

    # When a file is uploaded: load it, update dropdowns, then draw the first chart
    file_input.change(
        fn=load_file,
        inputs=file_input,
        outputs=[data_state, x_col, y_col, color_col, filter_col, kpi_output],
    ).then(
        fn=update_dashboard,
        inputs=dashboard_inputs,
        outputs=dashboard_outputs,
    )

    generate_btn.click(
        fn=update_dashboard,
        inputs=dashboard_inputs,
        outputs=dashboard_outputs,
    )

    # When the page opens: auto-load data/your_survey.csv, then draw the first chart
    dashboard.load(
        fn=load_default,
        inputs=None,
        outputs=[data_state, x_col, y_col, color_col, filter_col, kpi_output],
    ).then(
        fn=update_dashboard,
        inputs=dashboard_inputs,
        outputs=dashboard_outputs,
    )


# ============================================================
# 7. LAUNCH
# ============================================================

if __name__ == "__main__":
    print("Launching your dashboard...")
    dashboard.launch(
        share=False,      # set to True if you want a temporary public link
        inbrowser=True,   # opens your browser automatically
    )
