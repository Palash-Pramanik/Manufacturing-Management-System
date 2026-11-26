import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="Manufacturing OEE Analytics",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {background-color: #f6f8fb;}
    [data-testid="stMetric"] {
        background: white; padding: 16px; border-radius: 12px;
        border: 1px solid #e7ebf2;
    }
    div.block-container {padding-top: 1.5rem;}
    h1, h2, h3 {color: #172b4d;}
</style>
""", unsafe_allow_html=True)


def style_chart(fig):
    """Make chart numbers, axis ticks and hover values readable."""
    fig.update_layout(
        template="plotly_white",
        font=dict(color="#172b4d", size=13),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        hoverlabel=dict(
            bgcolor="#ffffff",
            font=dict(color="#172b4d", size=13)
        )
    )
    fig.update_xaxes(
        tickfont=dict(color="#172b4d"),
        title_font=dict(color="#172b4d"),
        color="#172b4d",
        gridcolor="#e7ebf2"
    )
    fig.update_yaxes(
        tickfont=dict(color="#172b4d"),
        title_font=dict(color="#172b4d"),
        color="#172b4d",
        gridcolor="#e7ebf2"
    )
    # Explicitly set the color of numeric labels displayed on the charts.
    fig.update_traces(textfont=dict(color="#172b4d"))
    for annotation in fig.layout.annotations:
        annotation.font = dict(color="#172b4d", size=12)
    return fig

REQUIRED = [
    "planned_production_time_minutes", "downtime_minutes",
    "ideal_cycle_time_seconds", "total_count", "good_count"
]

def clean_and_calculate(raw):
    data = raw.copy()
    data.columns = data.columns.astype(str).str.strip()
    for col in data.select_dtypes(include="object").columns:
        data[col] = data[col].astype("string").str.strip()

    missing = [c for c in REQUIRED if c not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    numeric = REQUIRED + [c for c in ["reject_count", "minor_stop_minutes"] if c in data.columns]
    for col in numeric:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    if "reject_count" not in data.columns:
        data["reject_count"] = data["total_count"] - data["good_count"]

    if "production_date" in data.columns:
        data["production_date"] = pd.to_datetime(data["production_date"], errors="coerce")

    data["run_time_minutes"] = (
        data["planned_production_time_minutes"] - data["downtime_minutes"]
    )
    data["run_time_seconds"] = data["run_time_minutes"] * 60

    data["availability"] = np.where(
        data["planned_production_time_minutes"] > 0,
        data["run_time_minutes"] / data["planned_production_time_minutes"] * 100,
        np.nan
    )
    data["performance"] = np.where(
        data["run_time_seconds"] > 0,
        data["ideal_cycle_time_seconds"] * data["total_count"] /
        data["run_time_seconds"] * 100,
        np.nan
    )
    data["quality"] = np.where(
        data["total_count"] > 0,
        data["good_count"] / data["total_count"] * 100,
        np.nan
    )
    data["oee"] = data["availability"] * data["performance"] * data["quality"] / 10000

    data["validation_issue"] = ""
    checks = [
        (data["planned_production_time_minutes"] < 0, "Negative planned time"),
        (data["downtime_minutes"] < 0, "Negative downtime"),
        (data["downtime_minutes"] > data["planned_production_time_minutes"], "Downtime exceeds planned time"),
        (data["total_count"] < 0, "Negative total count"),
        (data["good_count"] < 0, "Negative good count"),
        (data["good_count"] > data["total_count"], "Good count exceeds total count"),
        (data["ideal_cycle_time_seconds"] <= 0, "Invalid ideal cycle time"),
        (data["performance"] > 100, "Performance above 100% - investigate"),
        (data["oee"] > 100, "OEE above 100% - investigate")
    ]
    for mask, message in checks:
        data.loc[mask.fillna(False), "validation_issue"] += message + "; "

    return data

def weighted_kpis(data):
    planned = data["planned_production_time_minutes"].sum()
    downtime = data["downtime_minutes"].sum()
    runtime = planned - downtime
    total = data["total_count"].sum()
    good = data["good_count"].sum()
    ideal = (data["ideal_cycle_time_seconds"] * data["total_count"]).sum()

    availability = runtime / planned * 100 if planned > 0 else np.nan
    performance = ideal / (runtime * 60) * 100 if runtime > 0 else np.nan
    quality = good / total * 100 if total > 0 else np.nan
    oee = availability * performance * quality / 10000

    return {
        "Availability": availability,
        "Performance": performance,
        "Quality": quality,
        "OEE": oee,
        "Production": total,
        "Good units": good,
        "Rejected units": total - good,
        "Downtime": downtime
    }

def group_oee(data, group_col):
    rows = []
    for key, g in data.groupby(group_col, dropna=False):
        k = weighted_kpis(g)
        rows.append({
            group_col: "Not recorded" if pd.isna(key) else str(key),
            "Availability (%)": k["Availability"],
            "Performance (%)": k["Performance"],
            "Quality (%)": k["Quality"],
            "OEE (%)": k["OEE"],
            "Production": k["Production"],
            "Downtime (min)": k["Downtime"]
        })
    return pd.DataFrame(rows).sort_values("OEE (%)", ascending=False)

st.title("🏭 Manufacturing Line Efficiency & OEE Analytics")
st.caption("Interactive production performance dashboard | Upload your cleaned manufacturing dataset")

with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    st.divider()
    st.caption("Required fields")
    for c in REQUIRED:
        st.code(c, language=None)
    st.caption("Optional fields: production_date, machine_id, machine_name, shift, product, downtime_reason, production_line")

if uploaded is None:
    st.info("Upload your manufacturing CSV file to open the dashboard.")
    st.markdown("""
    **Expected dataset:** one row per production record, with planned time, downtime,
    ideal cycle time, total count and good count.

    **OEE formulas**
    - Availability = Run Time / Planned Production Time
    - Performance = Ideal Cycle Time × Total Count / Run Time
    - Quality = Good Count / Total Count
    - OEE = Availability × Performance × Quality
    """)
    st.stop()

try:
    raw = pd.read_csv(uploaded)
    df = clean_and_calculate(raw)
except Exception as e:
    st.error(f"Could not process this file: {e}")
    st.stop()

st.sidebar.success(f"Loaded {len(df):,} records")
with st.sidebar:
    st.header("Filters")
    filtered = df.copy()
    if "production_date" in filtered.columns and filtered["production_date"].notna().any():
        dates = filtered["production_date"].dropna()
        start, end = st.date_input(
            "Production date range",
            value=(dates.min().date(), dates.max().date()),
            min_value=dates.min().date(),
            max_value=dates.max().date()
        )
        filtered = filtered[
            filtered["production_date"].isna() |
            filtered["production_date"].dt.date.between(start, end)
        ]
    filter_cols = [c for c in ["production_line", "machine_id", "machine_name", "shift", "product"] if c in filtered.columns]
    for col in filter_cols:
        options = sorted(filtered[col].dropna().astype(str).unique().tolist())
        selected = st.multiselect(f"{col.replace('_', ' ').title()}", options, default=options)
        if selected:
            filtered = filtered[filtered[col].astype(str).isin(selected)]

if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

kpis = weighted_kpis(filtered)
st.subheader("Executive Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Overall OEE", f"{kpis['OEE']:.2f}%")
c2.metric("Availability", f"{kpis['Availability']:.2f}%")
c3.metric("Performance", f"{kpis['Performance']:.2f}%")
c4.metric("Quality", f"{kpis['Quality']:.2f}%")
c5, c6, c7, c8 = st.columns(4)
c5.metric("Total Production", f"{kpis['Production']:,.0f}")
c6.metric("Good Units", f"{kpis['Good units']:,.0f}")
c7.metric("Rejected Units", f"{kpis['Rejected units']:,.0f}")
c8.metric("Downtime", f"{kpis['Downtime']:,.0f} min")

st.divider()
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Machine Analysis", "Shift & Product", "Downtime", "Loss Analysis", "Data Quality"
])

with tab1:
    st.subheader("Machine-wise OEE")
    machine_col = "machine_name" if "machine_name" in filtered.columns else ("machine_id" if "machine_id" in filtered.columns else None)
    if machine_col:
        machine = group_oee(filtered, machine_col)
        fig = px.bar(machine.sort_values("OEE (%)"), x="OEE (%)", y=machine_col,
                     orientation="h", text_auto=".1f", title="OEE by Machine")
        fig.add_vline(x=85, line_dash="dash", annotation_text="85% reference")
        style_chart(fig)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(machine, use_container_width=True, hide_index=True)
    else:
        st.info("Add machine_id or machine_name to see machine-wise analysis.")

with tab2:
    left, right = st.columns(2)
    if "shift" in filtered.columns:
        shift = group_oee(filtered, "shift")
        with left:
            st.subheader("Shift-wise OEE")
            fig = px.bar(shift, x="shift", y="OEE (%)", text_auto=".1f")
            fig.add_hline(y=85, line_dash="dash", annotation_text="85% reference")
            style_chart(fig)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(shift, use_container_width=True, hide_index=True)
    else:
        left.info("No shift column found.")
    if "product" in filtered.columns:
        product = group_oee(filtered, "product")
        with right:
            st.subheader("Product-wise OEE")
            fig = px.bar(product, x="product", y="OEE (%)", text_auto=".1f")
            style_chart(fig)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(product, use_container_width=True, hide_index=True)
    else:
        right.info("No product column found.")

with tab3:
    st.subheader("Downtime Analysis")
    if "downtime_reason" in filtered.columns:
        down = filtered.groupby("downtime_reason", dropna=False)["downtime_minutes"].sum().reset_index()
        down["downtime_reason"] = down["downtime_reason"].fillna("Not recorded")
        down = down.sort_values("downtime_minutes", ascending=False)
        down["Cumulative %"] = down["downtime_minutes"].cumsum() / down["downtime_minutes"].sum() * 100
        fig = px.bar(down, x="downtime_reason", y="downtime_minutes", text_auto=".0f",
                     title="Downtime by Reason (Pareto)")
        fig.update_layout(xaxis_title="Downtime Reason", yaxis_title="Downtime (minutes)")
        style_chart(fig)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(down, use_container_width=True, hide_index=True)
    else:
        st.info("Add downtime_reason for downtime reason analysis.")

with tab4:
    st.subheader("Production Loss Breakdown")
    planned = filtered["planned_production_time_minutes"].sum()
    downtime = filtered["downtime_minutes"].sum()
    runtime = planned - downtime
    ideal_total = (filtered["ideal_cycle_time_seconds"] * filtered["total_count"]).sum() / 60
    good_ideal = (filtered["ideal_cycle_time_seconds"] * filtered["good_count"]).sum() / 60
    availability_loss = downtime
    performance_loss = runtime - ideal_total
    quality_loss = ideal_total - good_ideal
    waterfall = pd.DataFrame({
        "Stage": ["Planned Production", "Availability Loss", "Performance Loss", "Quality Loss", "Fully Productive Time"],
        "Minutes": [planned, availability_loss, performance_loss, quality_loss, good_ideal]
    })
    reconciled = availability_loss + performance_loss + quality_loss + good_ideal
    difference = planned - reconciled
    a, b = st.columns(2)
    a.metric("Planned Production Time", f"{planned:,.1f} min")
    b.metric("Reconciliation Difference", f"{difference:,.4f} min")
    if abs(difference) < 0.01:
        st.success("Loss reconciliation balances mathematically.")
    else:
        st.warning("Loss reconciliation does not balance. Check definitions, units and source records.")
    chart_data = waterfall.iloc[1:].copy()
    fig = px.bar(chart_data, x="Stage", y="Minutes", text_auto=".1f", title="Production Time Loss Components")
    style_chart(fig)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(waterfall, use_container_width=True, hide_index=True)
    if min(availability_loss, performance_loss, quality_loss, good_ideal) < -0.01:
        st.warning("A negative loss component exists. Investigate performance above 100%, counts and cycle-time assumptions.")

with tab5:
    st.subheader("Validation Summary")
    issues = filtered[filtered["validation_issue"].str.len() > 0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Records with flags", f"{len(issues):,}")
    m2.metric("Performance above 100%", f"{(filtered['performance'] > 100).sum():,}")
    m3.metric("OEE above 100%", f"{(filtered['oee'] > 100).sum():,}")
    st.caption("Flags are investigation prompts; they are not automatically deleted or capped.")
    st.dataframe(issues, use_container_width=True, hide_index=True)
    st.subheader("Missing Values")
    missing = filtered.isna().sum().reset_index()
    missing.columns = ["Column", "Missing Values"]
    st.dataframe(missing[missing["Missing Values"] > 0], use_container_width=True, hide_index=True)

st.divider()
st.subheader("Daily OEE Trend")
if "production_date" in filtered.columns and filtered["production_date"].notna().any():
    daily_rows = []
    for date, g in filtered.dropna(subset=["production_date"]).groupby(filtered.dropna(subset=["production_date"])["production_date"].dt.date):
        daily_rows.append({"Date": date, "OEE (%)": weighted_kpis(g)["OEE"]})
    daily = pd.DataFrame(daily_rows)
    fig = px.line(daily, x="Date", y="OEE (%)", markers=True, title="Daily Weighted OEE")
    fig.add_hline(y=85, line_dash="dash", annotation_text="85% reference")
    style_chart(fig)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Add a valid production_date column to see the daily OEE trend.")

st.subheader("Download Filtered Data")
csv = filtered.to_csv(index=False).encode("utf-8")
st.download_button("Download calculated data (CSV)", csv, "oee_calculated_filtered_data.csv", "text/csv")
st.caption("Note: The 85% line is shown as a reference benchmark only. Confirm the target used by your project or organization.")
