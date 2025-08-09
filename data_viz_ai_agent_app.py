# app.py
import os, re, json
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

# Load environment variables.
load_dotenv()

# ---- LLM (Gemini 1.5 Flash) ----
# pip install google-generativeai
import google.generativeai as genai

MODEL_NAME = "gemini-1.5-flash"
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    st.warning("GOOGLE_API_KEY not set. Set it before running for full functionality.")
else:
    genai.configure(api_key=GOOGLE_API_KEY)
    gemini = genai.GenerativeModel(MODEL_NAME)

# ---------------------------
# 0) Page setup
# ---------------------------
st.set_page_config(page_title="Data Visualization - CALIBER360 Agent (Demo)", layout="wide")
st.title("📊 Conversational Data Visualization - CALIBER360 Agent (Demo)")
st.caption("This demo uses CALIBER360’s sample dataset. Ask questions in plain English; the CALIBER360 Visualization AI Agent returns charts.")

DEFAULT_PATH = "2023top25msdrg_pivot_202407018.xlsm"
DEFAULT_SHEET = "All Data"

# ---------------------------
# 1) Load + clean data (no uploads)
# ---------------------------
@st.cache_data(show_spinner=False)
def load_default():
    if not os.path.exists(DEFAULT_PATH):
        raise FileNotFoundError(f"Default file not found: {DEFAULT_PATH}")
    df = pd.read_excel(DEFAULT_PATH, sheet_name=DEFAULT_SHEET, engine="openpyxl")
    return df

def to_numeric(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(r"[,$\s]", "", regex=True)
        .replace({"": np.nan, "nan": np.nan})
        .astype(float)
    )

def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    # normalize names
    df = df.rename(columns=lambda c: re.sub(r"\s+", "_", c.strip()))
    # coerce numerics when present
    numeric_candidates = [
        "Discharges","DischargesWithCharges","ValidCharges",
        "AvgChgPerStay","AvgChgPerDay","ALOS","sum_los","vlos","rank","COUNTY_CODE"
    ]
    for c in numeric_candidates:
        if c in df.columns:
            df[c] = to_numeric(df[c])
    if "DRGCode" in df.columns:
        df["DRGCode"] = df["DRGCode"].astype(str)
    return df

try:
    raw = load_default()
except Exception as e:
    st.error(str(e))
    st.stop()

df = clean_df(raw)

# ---------------------------
# 2) Dataset overview
# ---------------------------
st.success(f"Using CALIBER360 sample dataset: **{DEFAULT_PATH}** (sheet: **{DEFAULT_SHEET}**)")
with st.expander("About this dataset"):
    st.write("""
**Granularity:** DRG-level summary (statewide or facility groupings).  
**Common fields:**
- `FacilityNumber`, `FacilityName`, `COUNTY_CODE`
- `DRGCode`, `DRGDescription`
- `Discharges`, `DischargesWithCharges`
- `ValidCharges` (total $), `AvgChgPerStay`, `AvgChgPerDay`
- `ALOS` (average length of stay), `sum_los`, `vlos`
- `rank`, `sort`
""")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", f"{df.shape[1]}")
if "Discharges" in df.columns:
    c3.metric("Total Discharges", f"{int(df['Discharges'].fillna(0).sum()):,}")
if "ValidCharges" in df.columns:
    c4.metric("Total Valid Charges ($)", f"{df['ValidCharges'].fillna(0).sum():,.0f}")

st.subheader("Data Preview")
st.dataframe(df.head(25), use_container_width=True)

# Quick snapshots
snap1, snap2 = st.columns(2)
with snap1:
    if {"DRGDescription","Discharges"}.issubset(df.columns):
        top_drg = (
            df.groupby("DRGDescription", dropna=False)["Discharges"]
              .sum().sort_values(ascending=False).head(10).reset_index()
        )
        fig = px.bar(top_drg, x="DRGDescription", y="Discharges", title="Top 10 DRGs by Discharges")
        fig.update_layout(xaxis_title="", yaxis_title="Discharges")
        st.plotly_chart(fig, use_container_width=True)
with snap2:
    if {"DRGDescription","ValidCharges"}.issubset(df.columns):
        top_chg = (
            df.groupby("DRGDescription", dropna=False)["ValidCharges"]
              .sum().sort_values(ascending=False).head(10).reset_index()
        )
        fig2 = px.bar(top_chg, x="DRGDescription", y="ValidCharges", title="Top 10 DRGs by Total Charges ($)")
        fig2.update_layout(xaxis_title="", yaxis_title="Valid Charges ($)")
        st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ---------------------------
# 3) Chart-plan schema for Gemini
# ---------------------------
# Keep braces literal; only {columns} is a placeholder we replace manually.
SCHEMA_TEXT = r"""
Return ONLY JSON with this schema:
{
  "filters": [{"column":"...", "op":"eq|neq|gte|lte|contains", "value":"..."}],
  "groupby": ["column_name"],
  "metrics": [{"name":"Discharges","agg":"sum|min|max|mean|count"}],
  "chart": {
    "library":"plotly",
    "type":"bar|line|scatter|area|histogram",
    "x":"column_name_or_null",
    "y":["metric_or_column", "..."],
    "color":"column_name_or_null",
    "limit": 10,
    "sort":"-y|+y|-x|+x|null",
    "title":"Your chart title"
  },
  "narrative":"One or two sentence takeaway."
}
Rules:
- Use ONLY columns that exist in the dataset: {columns}
- If a metric is requested (e.g., sum of ValidCharges), compute via groupby.
- Prefer bar charts for rankings; scatter for relationships; line only for ordered or time-like x.
- If unsure, pick a reasonable default and keep JSON valid.
"""
def map_metric_name(name: str, metrics: list, cols_after_agg: list[str]) -> str | None:
    if not name:
        return None
    # If it's already a real column (groupby key), keep it
    if name in cols_after_agg:
        return name
    # If it's a metric name, map to renamed "<name>_<agg>"
    if metrics:
        for m in metrics:
            if name == m["name"]:
                cand = f"{m['name']}_{m['agg']}"
                if cand in cols_after_agg:
                    return cand
        # Fallbacks: try common suffixes if the model didn’t specify agg clearly
        for suffix in ("_sum", "_mean", "_max", "_min", "_count"):
            cand = f"{name}{suffix}"
            if cand in cols_after_agg:
                return cand
    # Last resort: return as-is (may be a non-aggregated/group column)
    return name

def call_gemini_to_make_plan(question: str, cols: list) -> dict:
    if not GOOGLE_API_KEY:
        return {
            "filters": [],
            "groupby": ["DRGDescription"] if "DRGDescription" in cols else [],
            "metrics": [{"name":"Discharges","agg":"sum"} if "Discharges" in cols else {"name": cols[0], "agg":"count"}],
            "chart": {"library":"plotly","type":"bar","x":"DRGDescription" if "DRGDescription" in cols else cols[0],
                      "y":["Discharges"] if "Discharges" in cols else [cols[1] if len(cols)>1 else cols[0]],
                      "color": None, "limit": 15, "sort": "-y", "title":"Top DRGs by Discharges"},
            "narrative": "Ranking by total discharges."
        }

    schema_filled = SCHEMA_TEXT.replace("{columns}", ", ".join(cols))
    prompt = (
        "You are a data viz planner for healthcare DRG data. "
        "Return STRICT JSON ONLY; no prose outside JSON.\n\n"
        + schema_filled
        + f"\n\nUser question: {question}\nReturn only JSON."
    )

    # try with modern config, then gracefully fall back
    try:
        response = gemini.generate_content(
            prompt,
            generation_config={"temperature": 0.2, "max_output_tokens": 1024,
                               "response_mime_type": "application/json"}  # may fail on older SDKs
        )
        text = (response.text or "").strip()
    except Exception:
        # Fallback path for older SDKs (no response_mime_type)
        response = gemini.generate_content(
            prompt,
            generation_config={"temperature": 0.2, "max_output_tokens": 1024}
        )
        # depending on SDK, text may be in different places
        text = ""
        try:
            text = (response.text or "").strip()
        except Exception:
            try:
                text = response.candidates[0].content.parts[0].text.strip()
            except Exception:
                pass

    # handle code fences / stray text
    if text.startswith("```"):
        text = text.strip("`")
        if "\n" in text:
            text = text.split("\n", 1)[1]

    # parse JSON or salvage the largest {...} block
    try:
        return json.loads(text)
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start:end+1])
        raise ValueError("Model did not return valid JSON:\n" + text[:500])


def validate_plan(plan: dict, cols: list):
    assert "chart" in plan and isinstance(plan["chart"], dict)
    ch = plan["chart"]
    assert ch["type"] in {"bar","line","scatter","area","histogram"}
    # Check column references
    if ch["type"] != "histogram":
        if ch.get("x") not in cols and ch.get("x") is not None:
            raise AssertionError("x not in columns")
    for f in plan.get("filters", []):
        assert f["column"] in cols
        assert f["op"] in {"eq","neq","gte","lte","contains"}
    for g in plan.get("groupby", []):
        assert g in cols
    for m in plan.get("metrics", []):
        assert m["agg"] in {"sum","mean","min","max","count"}
        # name may be non-numeric if using count; allow

st.subheader("Ask for a chart")
st.caption("Examples: **Top 15 DRGs by Discharges**, **Bar of AvgChgPerStay by DRG, sorted high to low**, **Scatter of ALOS vs AvgChgPerStay for top 30 Discharges**")
user_q = st.chat_input("Type a question about this dataset…")

if user_q:
    cols = list(df.columns)
    with st.spinner("Planning chart with CALIBER360 Data Visualization Agent…"):
        plan = call_gemini_to_make_plan(user_q, cols)

    # Validate plan
    try:
        validate_plan(plan, cols)
    except AssertionError:
        st.error("The AI plan referenced unsupported fields/options. Try rephrasing.")
        st.code(json.dumps(plan, indent=2))
        st.stop()

    # Apply filters
    work = df.copy()
    for f in plan.get("filters", []):
        col, op, val = f["column"], f["op"], f["value"]
        if op == "eq":        work = work[work[col] == val]
        elif op == "neq":     work = work[work[col] != val]
        elif op == "gte":     work = work[work[col] >= float(val)]
        elif op == "lte":     work = work[work[col] <= float(val)]
        elif op == "contains":work = work[work[col].astype(str).str.contains(str(val), case=False, na=False)]

    # Aggregation
    groupby = plan.get("groupby", [])
    metrics = plan.get("metrics", [])
    if groupby and metrics:
        agg_map, rename_map = {}, {}
        for m in metrics:
            name, agg = m["name"], m["agg"]
            if agg == "count":
                agg_map[name] = "count"
                rename_map[name] = f"{name}_count"
            else:
                agg_map[name] = agg
                rename_map[name] = f"{name}_{agg}"
        g = work.groupby(groupby, dropna=False).agg(agg_map).reset_index()
        g = g.rename(columns=rename_map)
    else:
        g = work.copy()

    # Build chart
    ch = plan["chart"]

    # Map x
    mapped_x = map_metric_name(ch.get("x"), metrics, list(g.columns))

    # Map y list (replace your existing y mapping with this)
    y_cols = ch.get("y") or []
    mapped_y = [map_metric_name(y, metrics, list(g.columns)) for y in y_cols]

    # sort & limit use mapped names
    plot_df = g.copy()
    sort = ch.get("sort")
    limit = ch.get("limit")
    if sort in {"-y", "+y"} and mapped_y:
        by = mapped_y[0]
        plot_df = plot_df.sort_values(by=by, ascending=(sort == "+y"))
    elif sort in {"-x", "+x"} and mapped_x in plot_df.columns:
        plot_df = plot_df.sort_values(by=mapped_x, ascending=(sort == "+x"))
    if limit:
        plot_df = plot_df.head(int(limit))

    # Build chart with mapped_x/mapped_y
    if ch["type"] == "histogram":
        fig = px.histogram(plot_df, x=mapped_x)
    elif ch["type"] == "bar":
        fig = px.bar(plot_df, x=mapped_x, y=mapped_y, barmode="group", color=ch.get("color"))
    elif ch["type"] == "line":
        fig = px.line(plot_df, x=mapped_x, y=mapped_y, color=ch.get("color"))
    elif ch["type"] == "scatter":
        fig = px.scatter(plot_df, x=mapped_x, y=(mapped_y[0] if mapped_y else None), color=ch.get("color"))
    elif ch["type"] == "area":
        fig = px.area(plot_df, x=mapped_x, y=(mapped_y[0] if mapped_y else None), color=ch.get("color"))


    fig.update_layout(title=ch.get("title"), legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Chart plan (JSON)"):
        st.code(json.dumps(plan, indent=2))
    with st.expander("Data sample used"):
        st.dataframe((g.head(50)), use_container_width=True)