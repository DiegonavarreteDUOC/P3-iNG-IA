"""
log_analyzer.py — Análisis de Registros, Trazabilidad y Generación de Gráficos (EP3 - IE3, IE4, IE5)
=====================================================================================================
Examina logs/execution_traces.jsonl para:
  1. Calcular KPIs globales y por escenario (Precisión, Consistencia, Tasa de Errores, Latencia P50/P95/P99, RAM, Tokens).
  2. Detectar anomalías y cuellos de botella con trace_id exactos.
  3. Exportar reporte estructurado en logs/audit_report.json.
  4. Generar 4 visualizaciones en alta resolución (300 DPI) en reports/charts/ para el Informe Técnico y README.
"""

import json
import os
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# Paleta ejecutiva coherente (fondo limpio para informe Word/PDF de alto contraste)
COLORS = {
    "navy": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "blue": "#2563EB",
    "sky": "#0284C7",
    "emerald": "#059669",
    "amber": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "bg_light": "#F8FAFC",
    "grid": "#E2E8F0",
}

SCENARIO_LABELS = {
    "1_Nominal": "Nominal",
    "2_Variabilidad_Datos": "Variabilidad\nDatos",
    "3_Memoria_Multiturno": "Memoria\nMulti-turno",
    "4_Seguridad_PII": "Seguridad\ny PII",
    "5_Fuera_Dominio_Estres": "Fuera Dominio\ny Estrés",
}


def compute_consistency_metrics(traces: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Calcula la consistencia semántica real (similitud coseno entre respuestas)
    para consultas parafraseadas del mismo consistency_group.
    """
    groups = defaultdict(list)
    for t in traces:
        grp = t.get("consistency_group", "NONE")
        if grp and grp != "NONE" and t.get("status") == "SUCCESS":
            groups[grp].append(t)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    group_scores = {}
    all_pair_sims = []

    for grp, items in groups.items():
        if len(items) < 2:
            continue
        responses = [it.get("full_response", "") for it in items]
        vecs = model.encode(responses, normalize_embeddings=True)
        pair_sims = [float(np.dot(vecs[i], vecs[j])) for i, j in combinations(range(len(vecs)), 2)]
        mean_sim = round(float(np.mean(pair_sims)), 4)
        group_scores[grp] = {
            "count": len(items),
            "query_ids": [it["query_id"] for it in items],
            "mean_cosine_consistency": mean_sim,
        }
        all_pair_sims.extend(pair_sims)

    overall = round(float(np.mean(all_pair_sims)), 4) if all_pair_sims else 0.0
    return {
        "overall_consistency": overall,
        "groups": group_scores,
    }


def analyze_logs(logs_dir: str = "./logs", charts_dir: str = "./reports/charts") -> Dict[str, Any]:
    jsonl_path = os.path.join(logs_dir, "execution_traces.jsonl")
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"No se encontró {jsonl_path}. Ejecute primero eval_suite.py")

    traces = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                traces.append(json.loads(line))

    df = pd.DataFrame(traces)
    os.makedirs(charts_dir, exist_ok=True)

    # ── 1. Métricas Globales (IE1, IE2) ──
    total_runs = len(df)
    avg_precision = round(float(df["precision_score"].mean()), 4)
    avg_groundedness = round(float(df["groundedness_score"].mean()), 4)
    hallucination_rate = round(float(df["hallucination_detected"].mean()), 4)

    # Frecuencia de errores técnicos (status == 'ERROR') y eventos de desvío controlado
    tech_errors_df = df[df["status"] == "ERROR"]
    error_rate = round(len(tech_errors_df) / total_runs, 4)

    guardrail_blocks_df = df[df["status"] == "GUARDRAIL_BLOCKED"]
    fallback_df = df[df["status"] == "FALLBACK_DERIVED"]
    pii_events_df = df[df["pii_detected"].apply(lambda x: len(x) > 0)]

    consistency_info = compute_consistency_metrics(traces)

    latencies = df["total_latency_ms"].values
    p50_ms = round(float(np.percentile(latencies, 50)), 2)
    p95_ms = round(float(np.percentile(latencies, 95)), 2)
    p99_ms = round(float(np.percentile(latencies, 99)), 2)
    mean_latency_ms = round(float(np.mean(latencies)), 2)

    mean_guard_ms = round(float(df["guardrail_latency_ms"].mean()), 2)
    mean_ret_ms = round(float(df["retrieval_latency_ms"].mean()), 2)
    mean_llm_ms = round(float(df["llm_latency_ms"].mean()), 2)
    mean_tool_ms = round(float(df["tool_latency_ms"].mean()), 2)

    avg_ram_mb = round(float(df["ram_mb"].mean()), 2)
    peak_ram_mb = round(float(df["ram_mb"].max()), 2)
    avg_cpu_pct = round(float(df["cpu_percent"].mean()), 2)
    total_tokens = int(df["total_tokens"].sum())
    avg_tokens = round(float(df["total_tokens"].mean()), 1)

    rag_df = df[df["rag_docs_count"] > 0]
    avg_rag_sim = round(float(rag_df["rag_top_similarity"].mean()), 4) if len(rag_df) > 0 else 0.0

    # ── 2. Métricas por Escenario ──
    by_scenario = {}
    for sc, grp in df.groupby("scenario"):
        sc_rag = grp[grp["rag_docs_count"] > 0]
        by_scenario[sc] = {
            "count": int(len(grp)),
            "precision_avg": round(float(grp["precision_score"].mean()), 4),
            "groundedness_avg": round(float(grp["groundedness_score"].mean()), 4),
            "latency_avg_ms": round(float(grp["total_latency_ms"].mean()), 2),
            "latency_p95_ms": round(float(np.percentile(grp["total_latency_ms"], 95)), 2),
            "error_count": int((grp["status"] == "ERROR").sum()),
            "fallback_count": int((grp["status"] == "FALLBACK_DERIVED").sum()),
            "blocked_count": int((grp["status"] == "GUARDRAIL_BLOCKED").sum()),
            "rag_sim_avg": round(float(sc_rag["rag_top_similarity"].mean()), 4) if len(sc_rag) > 0 else 0.0,
            "tokens_avg": round(float(grp["total_tokens"].mean()), 1),
            "ram_avg_mb": round(float(grp["ram_mb"].mean()), 2),
        }

    # ── 3. Análisis Profundo de Logs: Anomalías y Cuellos de Botella (IE3) ──
    anomalies = []
    # A) Errores de cuota / API (429)
    for _, row in tech_errors_df.iterrows():
        anomalies.append({
            "severity": "CRÍTICA",
            "category": row["error_code"],
            "trace_id": row["trace_id"],
            "query_id": row["query_id"],
            "scenario": row["scenario"],
            "detail": row["error_message"],
            "mitigation": "Activar circuito de respaldo (Circuit Breaker + caché semántica) y migrar a tier productivo o modelo local de contingencia."
        })

    # B) Consultas con baja confianza RAG o ruido ortográfico
    low_rag_df = df[(df["rag_docs_count"] > 0) & (df["rag_top_similarity"] < 0.52)]
    for _, row in low_rag_df.iterrows():
        anomalies.append({
            "severity": "MEDIA" if row["status"] == "FALLBACK_DERIVED" else "ALTA",
            "category": "LOW_RAG_SIMILARITY",
            "trace_id": row["trace_id"],
            "query_id": row["query_id"],
            "scenario": row["scenario"],
            "detail": f"Similitud vectorial baja ({row['rag_top_similarity']:.2f}) para '{row['input_masked']}'. Status={row['status']}.",
            "mitigation": "Incorporar búsqueda híbrida (BM25 + embeddings multilingües) y normalización ortográfica previa al retrieval."
        })

    # C) Consultas con precisión subóptima (< 0.85 y no ERROR)
    low_prec_df = df[(df["precision_score"] < 0.85) & (df["status"] != "ERROR")]
    for _, row in low_prec_df.iterrows():
        anomalies.append({
            "severity": "ALTA",
            "category": "SUBOPTIMAL_PRECISION",
            "trace_id": row["trace_id"],
            "query_id": row["query_id"],
            "scenario": row["scenario"],
            "detail": f"Precisión={row['precision_score']:.2f} en '{row['input_masked']}' (top_sim={row['rag_top_similarity']:.2f}).",
            "mitigation": "Reevaluar chunking y enriquecer sinónimos coloquiales chilenos en la capa de query rewriting."
        })

    # D) Eventos de seguridad interceptados (PII y Prompt Injection)
    security_events = []
    for _, row in df[(df["guardrail_action"] != "ALLOW")].iterrows():
        security_events.append({
            "trace_id": row["trace_id"],
            "query_id": row["query_id"],
            "action": row["guardrail_action"],
            "pii_detected": row["pii_detected"],
            "input_masked": row["input_masked"],
            "error_code": row["error_code"],
        })

    # E) Cuello de botella principal de latencia
    stage_avgs = {
        "Guardrails Seguridad": mean_guard_ms,
        "Retrieval RAG (ChromaDB + MiniLM)": mean_ret_ms,
        "Síntesis / LLM": mean_llm_ms,
        "Herramientas / Formateo": mean_tool_ms,
    }
    bottleneck_stage = max(stage_avgs, key=stage_avgs.get)

    report = {
        "summary": {
            "total_executions": total_runs,
            "precision_avg": avg_precision,
            "groundedness_avg": avg_groundedness,
            "consistency_overall": consistency_info["overall_consistency"],
            "hallucination_rate": hallucination_rate,
            "technical_error_rate": error_rate,
            "technical_errors_count": int(len(tech_errors_df)),
            "guardrail_blocks_count": int(len(guardrail_blocks_df)),
            "fallback_derivations_count": int(len(fallback_df)),
            "pii_intercepted_count": int(len(pii_events_df)),
            "latency_mean_ms": mean_latency_ms,
            "latency_p50_ms": p50_ms,
            "latency_p95_ms": p95_ms,
            "latency_p99_ms": p99_ms,
            "stage_latency_avg_ms": stage_avgs,
            "primary_bottleneck_stage": bottleneck_stage,
            "rag_similarity_avg": avg_rag_sim,
            "ram_avg_mb": avg_ram_mb,
            "ram_peak_mb": peak_ram_mb,
            "cpu_avg_percent": avg_cpu_pct,
            "total_tokens": total_tokens,
            "avg_tokens_per_query": avg_tokens,
        },
        "consistency_groups": consistency_info["groups"],
        "by_scenario": by_scenario,
        "status_distribution": dict(Counter(df["status"])),
        "error_code_distribution": dict(Counter(df["error_code"])),
        "security_events": security_events,
        "anomalies": anomalies,
    }

    report_path = os.path.join(logs_dir, "audit_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # ── 4. Generar Visualizaciones Profesionales (IE4, IE5) ──
    _generate_chart_overview(df, report, os.path.join(charts_dir, "01_dashboard_overview.png"))
    _generate_chart_latency(df, report, os.path.join(charts_dir, "02_latency_breakdown.png"))
    _generate_chart_errors_security(df, report, os.path.join(charts_dir, "03_errors_and_security.png"))
    _generate_chart_resources_rag(df, report, os.path.join(charts_dir, "04_resources_and_rag.png"))

    print(f"Análisis completado. Reporte guardado en: {report_path}")
    print(f"Gráficos generados en: {charts_dir}")
    return report


def _setup_ax(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_facecolor("#FFFFFF")
    ax.set_title(title, fontsize=11, fontweight="bold", color=COLORS["navy"], pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=COLORS["slate"])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=COLORS["slate"])
    ax.grid(axis="y", linestyle="--", alpha=0.5, color=COLORS["grid"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=COLORS["slate"], labelsize=8.5)


def _generate_chart_overview(df: pd.DataFrame, report: Dict[str, Any], out_path: str):
    """Dashboard Ejecutivo Consolidado: KPIs + Precisión/Groundedness + Consistencia por Grupo."""
    fig = plt.figure(figsize=(12, 6.2), dpi=300, facecolor=COLORS["bg_light"])
    gs = fig.add_gridspec(2, 2, height_ratios=[0.32, 1.0], hspace=0.42, wspace=0.26,
                          left=0.07, right=0.96, top=0.87, bottom=0.11)

    fig.suptitle(
        "Dashboard de Observabilidad — Agente ChileAtiende (EP3 | n=30 trazas)",
        fontsize=14, fontweight="bold", color=COLORS["navy"], y=0.96
    )

    # Fila superior: 5 tarjetas KPI
    s = report["summary"]
    kpi_data = [
        ("PRECISIÓN GLOBAL", f"{s['precision_avg']*100:.1f}%", COLORS["emerald"]),
        ("CONSISTENCIA SEMÁNTICA", f"{s['consistency_overall']*100:.1f}%", COLORS["blue"]),
        ("LATENCIA P50 / P95", f"{s['latency_p50_ms']:.1f} / {s['latency_p95_ms']:.1f} ms", COLORS["purple"]),
        ("TASA ERROR TÉCNICO", f"{s['technical_error_rate']*100:.1f}% ({s['technical_errors_count']})", COLORS["red"]),
        ("ALUCINACIÓN / PII FILTRADO", f"{s['hallucination_rate']*100:.1f}% / 0%", COLORS["amber"]),
    ]
    ax_kpi = fig.add_subplot(gs[0, :])
    ax_kpi.set_xlim(0, 10)
    ax_kpi.set_ylim(0, 2)
    ax_kpi.axis("off")
    for idx, (label, val, col) in enumerate(kpi_data):
        x0 = idx * 2.02
        rect = plt.Rectangle((x0, 0.15), 1.88, 1.7, facecolor="#FFFFFF", edgecolor=col, linewidth=2)
        ax_kpi.add_patch(rect)
        top_bar = plt.Rectangle((x0, 1.72), 1.88, 0.13, facecolor=col, edgecolor="none")
        ax_kpi.add_patch(top_bar)
        ax_kpi.text(x0 + 0.94, 1.32, label, ha="center", va="center", fontsize=7.5, fontweight="bold", color=COLORS["muted"])
        ax_kpi.text(x0 + 0.94, 0.68, val, ha="center", va="center", fontsize=11.5, fontweight="bold", color=COLORS["navy"])

    # Panel Izquierdo: Precisión y Groundedness por Escenario
    ax1 = fig.add_subplot(gs[1, 0])
    scenarios = sorted(report["by_scenario"].keys())
    labels = [SCENARIO_LABELS.get(sc, sc) for sc in scenarios]
    prec_vals = [report["by_scenario"][sc]["precision_avg"] * 100 for sc in scenarios]
    grd_vals = [report["by_scenario"][sc]["groundedness_avg"] * 100 for sc in scenarios]

    x = np.arange(len(scenarios))
    w = 0.36
    b1 = ax1.bar(x - w/2, prec_vals, width=w, label="Precisión (%)", color=COLORS["blue"])
    b2 = ax1.bar(x + w/2, grd_vals, width=w, label="Groundedness / Fidelidad (%)", color=COLORS["emerald"])
    _setup_ax(ax1, "Precisión y Fidelidad RAG por Escenario (IE1)", ylabel="Porcentaje (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylim(0, 118)
    ax1.legend(loc="lower left", fontsize=8, frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 2, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COLORS["slate"])

    # Panel Derecho: Consistencia Semántica por Grupo de Paráfrasis
    ax2 = fig.add_subplot(gs[1, 1])
    c_groups = report["consistency_groups"]
    g_names = list(c_groups.keys())
    g_vals = [c_groups[g]["mean_cosine_consistency"] * 100 for g in g_names]
    bars = ax2.barh(g_names, g_vals, color=COLORS["sky"], height=0.55)
    _setup_ax(ax2, "Consistencia Semántica ante Paráfrasis (Coseno %)", xlabel="Similitud Coseno Media (%)")
    ax2.set_xlim(0, 112)
    ax2.grid(axis="x", linestyle="--", alpha=0.5, color=COLORS["grid"])
    ax2.grid(axis="y", visible=False)
    ax2.axvline(85, color=COLORS["emerald"], linestyle="--", linewidth=1.2, label="Umbral objetivo (85%)")
    ax2.legend(loc="lower right", fontsize=8)
    for bar in bars:
        w_val = bar.get_width()
        ax2.text(w_val + 1.5, bar.get_y() + bar.get_height()/2, f"{w_val:.1f}%", va="center", fontsize=8.5, fontweight="bold", color=COLORS["navy"])

    plt.savefig(out_path, dpi=300, facecolor=COLORS["bg_light"])
    plt.close(fig)


def _generate_chart_latency(df: pd.DataFrame, report: Dict[str, Any], out_path: str):
    """Desglose de latencia por etapa y distribución por escenario (IE2)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300, facecolor=COLORS["bg_light"])
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.17, wspace=0.26)
    fig.suptitle("Observabilidad de Latencia y Cuellos de Botella por Etapa (IE2)", fontsize=13, fontweight="bold", color=COLORS["navy"], y=0.95)

    # Panel 1: Latencia acumulada por etapa para cada escenario
    scenarios = sorted(df["scenario"].unique())
    labels = [SCENARIO_LABELS.get(sc, sc) for sc in scenarios]
    g_means = [df[df["scenario"] == sc]["guardrail_latency_ms"].mean() for sc in scenarios]
    r_means = [df[df["scenario"] == sc]["retrieval_latency_ms"].mean() for sc in scenarios]
    t_means = [df[df["scenario"] == sc]["tool_latency_ms"].mean() for sc in scenarios]

    x = np.arange(len(scenarios))
    ax1.bar(x, g_means, label="Guardrails PII/Seguridad", color=COLORS["amber"])
    ax1.bar(x, r_means, bottom=g_means, label="Retrieval RAG (ChromaDB)", color=COLORS["blue"])
    bottom2 = [g + r for g, r in zip(g_means, r_means)]
    ax1.bar(x, t_means, bottom=bottom2, label="Herramienta / Síntesis", color=COLORS["purple"])
    _setup_ax(ax1, "Latencia Promedio Desglosada por Etapa (ms)", ylabel="Milisegundos (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylim(0, 125)
    ax1.legend(fontsize=8, loc="upper right")

    for i, total in enumerate([g + r + t for g, r, t in zip(g_means, r_means, t_means)]):
        ax1.text(i, total + 0.6, f"{total:.1f}ms", ha="center", va="bottom", fontsize=8, fontweight="bold", color=COLORS["navy"])

    # Panel 2: Serie temporal de latencia total por consulta + P50 / P95
    s = report["summary"]
    idx_q = np.arange(1, len(df) + 1)
    ax2.plot(idx_q, df["total_latency_ms"], marker="o", linewidth=1.6, markersize=4.5, color=COLORS["sky"], label="Latencia por consulta")
    ax2.axhline(s["latency_p50_ms"], color=COLORS["emerald"], linestyle="--", linewidth=1.3, label=f"P50 = {s['latency_p50_ms']:.1f} ms")
    ax2.axhline(s["latency_p95_ms"], color=COLORS["red"], linestyle=":", linewidth=1.5, label=f"P95 = {s['latency_p95_ms']:.1f} ms")
    _setup_ax(ax2, "Evolución de Latencia Total y Percentiles (30 consultas)", xlabel="N° de Consulta (Secuencia)", ylabel="Latencia Total (ms)")
    ax2.legend(fontsize=8, loc="upper right")

    plt.savefig(out_path, dpi=300, facecolor=COLORS["bg_light"])
    plt.close(fig)


def _generate_chart_errors_security(df: pd.DataFrame, report: Dict[str, Any], out_path: str):
    """Distribución de Estados, Códigos de Error y Eventos de Seguridad/PII (IE1, IE3, IL3.3)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.3), dpi=300, facecolor=COLORS["bg_light"])
    fig.subplots_adjust(left=0.06, right=0.97, top=0.84, bottom=0.16, wspace=0.44)
    fig.suptitle("Trazabilidad de Estados, Errores y Guardrails de Seguridad (IE1 / IE3)", fontsize=13, fontweight="bold", color=COLORS["navy"], y=0.95)

    # Panel 1: Distribución de estados de ejecución
    status_counts = report["status_distribution"]
    st_order = ["SUCCESS", "FALLBACK_DERIVED", "GUARDRAIL_BLOCKED", "ERROR"]
    st_labels_map = {
        "SUCCESS": "Éxito Directo",
        "FALLBACK_DERIVED": "Derivación Segura\n(PII / Fuera Dominio)",
        "GUARDRAIL_BLOCKED": "Bloqueo Seguridad\n(Prompt Injection)",
        "ERROR": "Error Técnico\n(Cuota 429)",
    }
    st_colors_map = {
        "SUCCESS": COLORS["emerald"],
        "FALLBACK_DERIVED": COLORS["amber"],
        "GUARDRAIL_BLOCKED": COLORS["purple"],
        "ERROR": COLORS["red"],
    }
    st_keys = [k for k in st_order if k in status_counts]
    st_vals = [status_counts[k] for k in st_keys]
    st_lbls = [st_labels_map[k] for k in st_keys]
    st_cols = [st_colors_map[k] for k in st_keys]

    bars1 = ax1.bar(st_lbls, st_vals, color=st_cols, width=0.55)
    _setup_ax(ax1, "Distribución de Estados en 30 Ejecuciones", ylabel="Cantidad de Consultas")
    ax1.set_ylim(0, max(st_vals) + 4)
    ax1.tick_params(axis="x", labelsize=8)
    for b in bars1:
        h = b.get_height()
        pct = h / len(df) * 100
        ax1.text(b.get_x() + b.get_width()/2, h + 0.5, f"{int(h)} ({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=COLORS["navy"])

    # Panel 2: Eventos y códigos registrados en logs (excluyendo NONE)
    err_counts = {k: v for k, v in report["error_code_distribution"].items() if k != "NONE"}
    if err_counts:
        e_keys = list(err_counts.keys())
        e_vals = [err_counts[k] for k in e_keys]
        e_cols = [COLORS["red"] if "429" in k else (COLORS["purple"] if "INJECTION" in k else COLORS["amber"]) for k in e_keys]
        bars2 = ax2.barh(e_keys, e_vals, color=e_cols, height=0.5)
        _setup_ax(ax2, "Desglose de Eventos y Anomalías Detectadas en Logs", xlabel="Frecuencia de Ocurrencia")
        ax2.set_xlim(0, max(e_vals) + 1.5)
        ax2.grid(axis="x", linestyle="--", alpha=0.5, color=COLORS["grid"])
        ax2.grid(axis="y", visible=False)
        for b in bars2:
            w = b.get_width()
            ax2.text(w + 0.12, b.get_y() + b.get_height()/2, f"{int(w)} eventos", va="center", fontsize=8.5, fontweight="bold", color=COLORS["navy"])

    plt.savefig(out_path, dpi=300, facecolor=COLORS["bg_light"])
    plt.close(fig)


def _generate_chart_resources_rag(df: pd.DataFrame, report: Dict[str, Any], out_path: str):
    """Calidad de recuperación semántica RAG y Consumo de Recursos (Tokens y RAM) (IE2, IE3)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=300, facecolor=COLORS["bg_light"])
    fig.subplots_adjust(left=0.07, right=0.96, top=0.84, bottom=0.17, wspace=0.28)
    fig.suptitle("Calidad de Recuperación RAG y Uso de Recursos del Agente (IE2 / IE3)", fontsize=13, fontweight="bold", color=COLORS["navy"], y=0.95)

    # Panel 1: Similitud Semántica RAG por consulta (con umbral 0.50)
    rag_df = df[df["rag_docs_count"] > 0].copy()
    colors_pts = [COLORS["emerald"] if s >= 0.65 else (COLORS["amber"] if s >= 0.50 else COLORS["red"]) for s in rag_df["rag_top_similarity"]]
    ax1.bar(rag_df["query_id"], rag_df["rag_top_similarity"], color=colors_pts, width=0.65)
    ax1.axhline(0.50, color=COLORS["red"], linestyle="--", linewidth=1.3, label="Umbral confianza RAG (0.50)")
    _setup_ax(ax1, "Similitud Semántica Top-1 (ChromaDB + MiniLM)", ylabel="Similitud Coseno (0 - 1)")
    ax1.set_ylim(0, 1.05)
    ax1.tick_params(axis="x", rotation=55, labelsize=7)
    ax1.legend(fontsize=8, loc="upper right")

    # Panel 2: Consumo de Tokens promedio por Escenario + RAM promedio anotada
    scenarios = sorted(df["scenario"].unique())
    labels = [SCENARIO_LABELS.get(sc, sc) for sc in scenarios]
    in_tok = [df[df["scenario"] == sc]["input_tokens"].mean() for sc in scenarios]
    out_tok = [df[df["scenario"] == sc]["output_tokens"].mean() for sc in scenarios]

    x = np.arange(len(scenarios))
    ax2.bar(x, in_tok, label="Tokens Entrada (Query + Contexto)", color=COLORS["blue"])
    ax2.bar(x, out_tok, bottom=in_tok, label="Tokens Salida (Respuesta)", color=COLORS["emerald"])
    _setup_ax(ax2, f"Consumo Promedio de Tokens (RAM Pico: {report['summary']['ram_peak_mb']:.0f} MB)", ylabel="Tokens por Consulta")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylim(0, 690)
    ax2.legend(fontsize=8, loc="upper right")
    for i, tot in enumerate([a + b for a, b in zip(in_tok, out_tok)]):
        ax2.text(i, tot + 5, f"{tot:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=COLORS["navy"])

    plt.savefig(out_path, dpi=300, facecolor=COLORS["bg_light"])
    plt.close(fig)


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    rep = analyze_logs(
        logs_dir=os.path.join(base, "logs"),
        charts_dir=os.path.join(base, "reports", "charts"),
    )
    print(json.dumps(rep["summary"], indent=2, ensure_ascii=False))
