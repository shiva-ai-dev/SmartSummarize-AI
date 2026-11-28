import streamlit as st
import pandas as pd
import plotly.express as px
from database.db import get_all_summaries

st.title("📊 Advanced Analytics Dashboard")
st.write("Monitor your usage statistics, source distribution, and summarization activity.")

summaries = get_all_summaries()

if not summaries:
    st.info("No summarization activity recorded yet. Generate summaries to populate dashboard analytics!")
else:
    df = pd.DataFrame(summaries)

    # Top KPI Metrics
    total_summaries = len(df)
    total_original_words = df["original_words"].sum() if "original_words" in df else 0
    total_summary_words = df["summary_words"].sum() if "summary_words" in df else 0
    avg_reduction = round(df["reduction_percent"].mean(), 1) if "reduction_percent" in df else 0.0

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Total Summaries", f"{total_summaries:,}")
    kpi2.metric("Total Words Processed", f"{total_original_words:,}")
    kpi3.metric("Words Saved", f"{total_original_words - total_summary_words:,}")
    kpi4.metric("Avg Size Reduction", f"{avg_reduction}%")

    st.divider()

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("### 📈 Summaries by Source Type")
        source_counts = df["source_type"].value_counts().reset_index()
        source_counts.columns = ["Source Type", "Count"]
        fig_source = px.pie(
            source_counts,
            names="Source Type",
            values="Count",
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig_source.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=300)
        st.plotly_chart(fig_source, use_container_width=True)

    with chart_col2:
        st.markdown("### ⚙️ Summarization Engine Usage")
        method_counts = df["method"].value_counts().reset_index()
        method_counts.columns = ["Method", "Count"]
        fig_method = px.bar(
            method_counts,
            x="Method",
            y="Count",
            color="Method",
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig_method.update_layout(showlegend=False, margin=dict(t=20, b=20, l=20, r=20), height=300)
        st.plotly_chart(fig_method, use_container_width=True)

    st.divider()

    st.markdown("### 🕒 Recent Activity Log")
    display_df = df[["timestamp", "source_type", "title", "length_mode", "reduction_percent"]]
    display_df.columns = ["Timestamp", "Source", "Title", "Length", "Reduction %"]
    st.dataframe(display_df.head(10), use_container_width=True)
