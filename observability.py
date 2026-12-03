"""
observability.py — Motor de Observabilidad, Métricas y Trazabilidad (EP3 - IE1, IE2, IE3)
=========================================================================================
Registra cada ejecución del agente con estructura estilo OpenTelemetry / LangSmith local:
  - Trazabilidad (trace_id, spans por etapa, herramientas, documentos RAG recuperados)
  - Calidad (precisión, groundedness/fidelidad, consistencia por grupo)
  - Rendimiento (latencia total y desglosada, percentiles)
  - Recursos (RAM MB, CPU %, tokens de entrada/salida y costo estimado)
  - Seguridad (PII detectado, guardrails aplicados, códigos de error)
"""

import csv
import json
import os
import time
import tracemalloc
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

try:
    import psutil
    _PROCESS = psutil.Process(os.getpid())
except ImportError:
    psutil = None
    _PROCESS = None


@dataclass
class ExecutionTrace:
    """Registro estructurado de una traza completa de ejecución del agente."""
    trace_id: str
    timestamp: str
    query_id: str
    scenario: str
    consistency_group: str
    execution_mode: str
    input_masked: str
    expected_intent: str
    expected_tool: str
    tools_invoked: List[str] = field(default_factory=list)
    rag_docs_count: int = 0
    rag_top_similarity: float = 0.0
    rag_top_source: str = "N/A"
    # Latencias desglosadas (IE2)
    guardrail_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    tool_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    # Uso de recursos (IE2)
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    ram_mb: float = 0.0
    cpu_percent: float = 0.0
    # Calidad y confiabilidad (IE1)
    precision_score: float = 0.0
    groundedness_score: float = 0.0
    hallucination_detected: bool = False
    # Seguridad y estado (IE1, IE3, IL3.3)
    pii_detected: List[str] = field(default_factory=list)
    guardrail_action: str = "ALLOW"
    status: str = "SUCCESS"
    error_code: str = "NONE"
    error_message: str = ""
    response_preview: str = ""
    full_response: str = ""


class ResourceMonitor:
    """Captura métricas reales de RAM, CPU y estimación de tokens."""

    @staticmethod
    def get_ram_mb() -> float:
        if _PROCESS is not None:
            return round(_PROCESS.memory_info().rss / (1024 * 1024), 2)
        if not tracemalloc.is_tracing():
            tracemalloc.start()
        current, _ = tracemalloc.get_traced_memory()
        return round(current / (1024 * 1024), 2)

    @staticmethod
    def get_cpu_percent() -> float:
        if _PROCESS is not None and psutil is not None:
            cores = psutil.cpu_count(logical=True) or 1
            return round(min(100.0, _PROCESS.cpu_percent(interval=None) / cores), 2)
        return 0.0

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Estimación conservadora (~4 caracteres por token en español)."""
        if not text:
            return 0
        return max(1, int(round(len(text) / 3.8)))


class ObservabilityTracer:
    """Gestiona el almacenamiento de trazas en JSONL y resumen tabular en CSV."""

    def __init__(self, logs_dir: str = "./logs"):
        self.logs_dir = logs_dir
        os.makedirs(self.logs_dir, exist_ok=True)
        self.jsonl_path = os.path.join(self.logs_dir, "execution_traces.jsonl")
        self.csv_path = os.path.join(self.logs_dir, "metrics_summary.csv")

    def reset_logs(self):
        """Limpia los logs previos al iniciar una nueva corrida limpia de benchmark."""
        for path in (self.jsonl_path, self.csv_path):
            if os.path.exists(path):
                os.remove(path)

    def create_trace_id(self) -> str:
        return f"tr-{uuid.uuid4().hex[:10]}"

    def now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def log_trace(self, trace: ExecutionTrace):
        """Guarda la traza en formato JSONL (estándar de observabilidad)."""
        record = asdict(trace)
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def load_traces(self) -> List[Dict[str, Any]]:
        """Carga todas las trazas registradas desde el archivo JSONL."""
        if not os.path.exists(self.jsonl_path):
            return []
        traces = []
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    traces.append(json.loads(line))
        return traces

    def export_csv(self) -> str:
        """Exporta las métricas numéricas y categóricas clave a CSV para análisis y BI."""
        traces = self.load_traces()
        if not traces:
            return self.csv_path

        fieldnames = [
            "trace_id", "timestamp", "query_id", "scenario", "consistency_group",
            "execution_mode", "input_masked", "expected_tool", "tools_invoked",
            "rag_docs_count", "rag_top_similarity", "rag_top_source",
            "guardrail_latency_ms", "retrieval_latency_ms", "llm_latency_ms",
            "tool_latency_ms", "total_latency_ms", "input_tokens", "output_tokens",
            "total_tokens", "ram_mb", "cpu_percent", "precision_score",
            "groundedness_score", "hallucination_detected", "pii_detected",
            "guardrail_action", "status", "error_code"
        ]

        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for t in traces:
                row = {k: t.get(k, "") for k in fieldnames}
                row["tools_invoked"] = "|".join(t.get("tools_invoked", []))
                row["pii_detected"] = "|".join(t.get("pii_detected", []))
                writer.writerow(row)
        return self.csv_path


class TimerSpan:
    """Context manager simple para cronometrar etapas en milisegundos."""
    def __init__(self):
        self.start = 0.0
        self.elapsed_ms = 0.0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed_ms = round((time.perf_counter() - self.start) * 1000.0, 2)
