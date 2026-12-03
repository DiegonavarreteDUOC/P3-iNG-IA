"""
dashboard.py — Dashboard Interactivo de Observabilidad (EP3 - IE4)
==================================================================
Visualiza en tiempo real el comportamiento del Agente ChileAtiende a partir de:
  - logs/execution_traces.jsonl
  - logs/audit_report.json

Ejecución local:
  streamlit run dashboard.py
"""

import json
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Observabilidad Agente ChileAtiende — EP3",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSONL_PATH = os.path.join(BASE_DIR, "logs", "execution_traces.jsonl")
REPORT_PATH = os.path.join(BASE_DIR, "logs", "audit_report.json")


@st.cache_data
def load_data():
    if not os.path.exists(JSONL_PATH):
        return pd.DataFrame(), {}
    rows = []
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)

    report = {}
    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH, "r", encoding="utf-8") as f:
            report = json.load(f)
    return df, report


df, report = load_data()

st.title("📊 Dashboard de Observabilidad — Agente ChileAtiende (EP3)")
st.caption("ISY1010 Ingeniería de Soluciones con IA | Monitoreo de Precisión, Latencia, Consistencia, Recursos y Seguridad")

if df.empty:
    st.warning("No se encontraron logs en `logs/execution_traces.jsonl`. Ejecute primero `python eval_suite.py` y `python log_analyzer.py`.")
    st.stop()

# ── Barra lateral de filtros ──
st.sidebar.header("Filtros de Monitoreo")
scenarios_avail = sorted(df["scenario"].unique().tolist())
sel_scenarios = st.sidebar.multiselect("Escenarios", scenarios_avail, default=scenarios_avail)

statuses_avail = sorted(df["status"].unique().tolist())
sel_statuses = st.sidebar.multiselect("Estados de Ejecución", statuses_avail, default=statuses_avail)

fdf = df[df["scenario"].isin(sel_scenarios) & df["status"].isin(sel_statuses)].copy()

# ── KPIs Principales ──
summary = report.get("summary", {})
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Precisión Promedio (IE1)", f"{fdf['precision_score'].mean()*100:.1f}%", f"n={len(fdf)} trazas")
c2.metric("Consistencia Semántica", f"{summary.get('consistency_overall', 0)*100:.1f}%", "Similitud coseno")
c3.metric("Latencia P50 / P95 (IE2)", f"{fdf['total_latency_ms'].quantile(0.5):.1f} ms", f"P95: {fdf['total_latency_ms'].quantile(0.95):.1f} ms")
c4.metric("Tasa Error Técnico", f"{(fdf['status']=='ERROR').mean()*100:.1f}%", f"{int((fdf['status']=='ERROR').sum())} eventos")
c5.metric("RAM Pico / Tokens Prom.", f"{fdf['ram_mb'].max():.0f} MB", f"{fdf['total_tokens'].mean():.0f} tok/consulta")

st.divider()

# ── Fila 1 de Gráficos: Calidad y Latencia ──
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("1. Precisión y Groundedness por Escenario (IE1)")
    grp_sc = fdf.groupby("scenario", as_index=False)[["precision_score", "groundedness_score"]].mean()
    grp_sc["precision_score"] *= 100
    grp_sc["groundedness_score"] *= 100
    fig_qual = px.bar(
        grp_sc,
        x="scenario",
        y=["precision_score", "groundedness_score"],
        barmode="group",
        labels={"value": "Porcentaje (%)", "scenario": "Escenario", "variable": "Métrica"},
        color_discrete_sequence=["#2563EB", "#059669"],
    )
    fig_qual.update_layout(yaxis_range=[0, 110], legend_title_text="")
    st.plotly_chart(fig_qual, use_container_width=True)

with col_b:
    st.subheader("2. Desglose de Latencia por Etapa (IE2)")
    lat_sc = fdf.groupby("scenario", as_index=False)[["guardrail_latency_ms", "retrieval_latency_ms", "tool_latency_ms"]].mean()
    fig_lat = px.bar(
        lat_sc,
        x="scenario",
        y=["guardrail_latency_ms", "retrieval_latency_ms", "tool_latency_ms"],
        labels={"value": "Milisegundos (ms)", "scenario": "Escenario", "variable": "Etapa"},
        color_discrete_sequence=["#D97706", "#2563EB", "#7C3AED"],
    )
    fig_lat.update_layout(legend_title_text="")
    st.plotly_chart(fig_lat, use_container_width=True)

# ── Fila 2 de Gráficos: Similitud RAG y Seguridad/Errores ──
col_c, col_d = st.columns(2)

with col_c:
    st.subheader("3. Calidad de Recuperación Semántica RAG (IE3)")
    rag_only = fdf[fdf["rag_docs_count"] > 0]
    if not rag_only.empty:
        fig_rag = px.bar(
            rag_only,
            x="query_id",
            y="rag_top_similarity",
            color="status",
            hover_data=["input_masked", "rag_top_source", "precision_score"],
            labels={"rag_top_similarity": "Similitud Coseno Top-1", "query_id": "ID Consulta"},
            color_discrete_map={
                "SUCCESS": "#059669",
                "FALLBACK_DERIVED": "#D97706",
                "ERROR": "#DC2626",
            },
        )
        fig_rag.add_hline(y=0.50, line_dash="dash", line_color="#DC2626", annotation_text="Umbral Confianza (0.50)")
        fig_rag.update_layout(yaxis_range=[0, 1.05])
        st.plotly_chart(fig_rag, use_container_width=True)
    else:
        st.info("No hay trazas con invocación RAG en los filtros actuales.")

with col_d:
    st.subheader("4. Estados, Errores y Guardrails de Seguridad (IL3.3)")
    st_counts = fdf["status"].value_counts().reset_index()
    st_counts.columns = ["Estado", "Cantidad"]
    fig_st = px.pie(
        st_counts,
        names="Estado",
        values="Cantidad",
        hole=0.45,
        color="Estado",
        color_discrete_map={
            "SUCCESS": "#059669",
            "FALLBACK_DERIVED": "#D97706",
            "GUARDRAIL_BLOCKED": "#7C3AED",
            "ERROR": "#DC2626",
        },
    )
    st.plotly_chart(fig_st, use_container_width=True)

st.divider()

# ── Fila 3: Consistencia Semántica y Recursos ──
col_e, col_f = st.columns(2)

with col_e:
    st.subheader("5. Consistencia ante Paráfrasis por Grupo (IE1)")
    c_groups = report.get("consistency_groups", {})
    if c_groups:
        cdf = pd.DataFrame([
            {"Grupo": k, "Consultas": ", ".join(v["query_ids"]), "Consistencia (%)": round(v["mean_cosine_consistency"]*100, 1)}
            for k, v in c_groups.items()
        ])
        st.dataframe(cdf, use_container_width=True, hide_index=True)

with col_f:
    st.subheader("6. Consumo de Tokens por Escenario (IE2)")
    tok_sc = fdf.groupby("scenario", as_index=False)[["input_tokens", "output_tokens", "total_tokens"]].mean()
    fig_tok = px.bar(
        tok_sc,
        x="scenario",
        y=["input_tokens", "output_tokens"],
        labels={"value": "Tokens promedio", "scenario": "Escenario"},
        color_discrete_sequence=["#0284C7", "#10B981"],
    )
    st.plotly_chart(fig_tok, use_container_width=True)

st.divider()

# ── Panel de Anomalías y Auditoría de Logs (IE3) ──
st.subheader("🔍 Auditoría de Anomalías y Eventos de Seguridad (IE3 / IL3.3)")
tab1, tab2, tab3 = st.tabs(["Anomalías Detectadas", "Eventos de Privacidad / Seguridad", "Inspector de Trazas (Logs)"])

with tab1:
    anomalies = report.get("anomalies", [])
    if anomalies:
        st.dataframe(pd.DataFrame(anomalies), use_container_width=True, hide_index=True)
    else:
        st.success("Sin anomalías detectadas.")

with tab2:
    sec_events = report.get("security_events", [])
    if sec_events:
        st.dataframe(pd.DataFrame(sec_events), use_container_width=True, hide_index=True)
    else:
        st.info("No se registraron eventos de seguridad.")

with tab3:
    cols_show = [
        "trace_id", "query_id", "scenario", "input_masked", "tools_invoked",
        "rag_top_similarity", "total_latency_ms", "total_tokens", "ram_mb",
        "precision_score", "groundedness_score", "status", "error_code"
    ]
    st.dataframe(fdf[cols_show], use_container_width=True, hide_index=True)
