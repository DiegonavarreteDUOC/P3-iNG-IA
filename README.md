# Observabilidad, Trazabilidad y Seguridad — Agente ChileAtiende (EP3 - ISY1010)

Este repositorio corresponde a la **Evaluación Parcial N°3** de la asignatura *Ingeniería de Soluciones con IA* (ISY1010). Evoluciona el agente funcional desarrollado en EP1 y EP2 para **ChileAtiende** incorporando:

- **Observabilidad integral (IE1, IE2):** Medición de precisión, groundedness/fidelidad, consistencia semántica inter-paráfrasis, frecuencia de errores, latencia desglosada por etapa (P50/P95/P99), uso de RAM/CPU y consumo de tokens.
- **Trazabilidad y auditoría de logs (IE3):** Registro estructurado JSONL estilo OpenTelemetry (`trace_id`, spans por etapa, similitud vectorial Top-1, herramientas invocadas y códigos de error) junto a un analizador automático de anomalías y cuellos de botella.
- **Dashboard interactivo de monitoreo (IE4):** Aplicación visual en **Streamlit + Plotly** y reportes gráficos en alta resolución (`reports/charts/`).
- **Seguridad y uso responsable en producción (IL3.3):** Capa preventiva de anonimización de PII (RUT, correos, teléfonos, credenciales) alineada con la **Ley N° 19.628** y **Ley N° 21.719** de Chile, más detección de *Prompt Injection* (OWASP LLM01).

---

## 1. Arquitectura de Observabilidad y Seguridad

```mermaid
flowchart TD
    User([Ciudadano / Suite de 30 Casos]) -->|Consulta| Guard[SecurityGuardrails\nPII Masking Ley 21.719\nAnti-Prompt Injection]
    Guard -->|Bloqueo o Derivación PII| Deriv[derivar_ejecutivo\nCall Center 101]
    Guard -->|Consulta sanitizada| Mem[Memoria Corto Plazo\nVentana k=5 + Anáfora]
    Mem --> RAG[buscar_tramite\nChromaDB + all-MiniLM-L6-v2\nRe-ranking Híbrido]
    RAG -->|Similitud < 0.50| Deriv
    RAG -->|Similitud >= 0.50| Synth[Síntesis y Formateo\nGemini 3.8 Flash / Motor Determinista\nredactar_resumen]
    Synth --> OutCheck[Validación Post-Generación\nGroundedness & 0% PII Leak]
    OutCheck --> User
    Deriv --> User

    Guard -.->|Span Guardrail| Tracer[(ObservabilityTracer\nlogs/execution_traces.jsonl\nlogs/metrics_summary.csv)]
    RAG -.->|Span Retrieval + Sim| Tracer
    Synth -.->|Span LLM + Tokens + RAM| Tracer
    OutCheck -.->|Precisión + Groundedness| Tracer

    Tracer --> Analyzer[log_analyzer.py\nDetección Anomalías & Cuellos de Botella]
    Tracer --> Dash[dashboard.py\nStreamlit + Plotly Interactivo]
    Analyzer --> Charts[reports/charts/*.png\nlogs/audit_report.json]
```

---

## 2. Resumen de Resultados Obtenidos (Suite n = 30 consultas)

| Métrica de Observabilidad | Resultado Obtenido | Indicador |
|---|---|---|
| **Precisión Global** | **89.0%** (100% en Nominal, Memoria y Seguridad) | IE1 |
| **Fidelidad / Groundedness RAG** | **99.5%** (0.0% tasa de alucinaciones) | IE1 |
| **Consistencia Semántica (Paráfrasis)** | **98.7%** (similitud coseno media en 5 grupos) | IE1 |
| **Tasa de Error Técnico** | **6.7%** (2 eventos `RATE_LIMIT_429` controlados) | IE1 / IE3 |
| **Latencia Media / P50 / P95 / P99** | **72.1 / 96.4 / 102.4 / 104.6 ms** | IE2 |
| **Cuello de Botella Local Principal** | **Retrieval RAG (71.95 ms prom., 99.8% del pipeline local)** | IE2 / IE3 |
| **Uso de Recursos (RAM Pico / CPU / Tokens)** | **656.4 MB / 35.0% CPU / 382.6 tokens/consulta** | IE2 |
| **Privacidad y Seguridad (PII / Injection)** | **100% interceptado** (3 PII anonimizados, 2 ataques bloqueados) | IL3.3 |

---

## 3. Visualizaciones del Dashboard de Monitoreo (IE4)

![Dashboard Ejecutivo](reports/charts/01_dashboard_overview.png)
![Desglose de Latencia](reports/charts/02_latency_breakdown.png)
![Errores y Seguridad](reports/charts/03_errors_and_security.png)
![Recursos y RAG](reports/charts/04_resources_and_rag.png)

---

## 4. Estructura del Repositorio

```text
Proyecto_Observabilidad_ChileAtiende/
├── agent_ep3.py                  # Agente ChileAtiende instrumentado (modo local y live Gemini)
├── observability.py              # Tracer JSONL/CSV, TimerSpan y ResourceMonitor (psutil)
├── security_guardrails.py        # Anonimización PII (RUT/email/tel), anti-injection y grounding check
├── eval_suite.py                 # Batería de 30 pruebas en 5 escenarios con variabilidad de datos
├── log_analyzer.py               # Auditoría de logs, anomalías y generación de gráficos 300 DPI
├── dashboard.py                  # Dashboard interactivo en Streamlit + Plotly
├── Observabilidad_EP3_Colab.ipynb# Notebook listo para Google Colab
├── requirements.txt              # Dependencias del proyecto
├── data/
│   └── fichas_tramites.txt       # Base documental oficial (6 trámites de ChileAtiende)
├── logs/
│   ├── execution_traces.jsonl    # Trazas completas de ejecución (sin PII en texto plano)
│   ├── metrics_summary.csv       # Resumen tabular exportable a PowerBI / Excel
│   └── audit_report.json         # Reporte consolidado de KPIs y anomalías
└── reports/
    └── charts/                   # Visualizaciones PNG en alta resolución
```

---

## 5. Instrucciones de Instalación y Ejecución

### Paso 1: Instalar dependencias
```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / Mac

pip install -r requirements.txt
```

### Paso 2: Ejecutar la batería de pruebas con variabilidad de datos
```bash
# Modo benchmark reproducible (sin depender de cuota API externa):
python eval_suite.py --mode local

# Opcional — Modo en vivo con Google Gemini 3.8 Flash:
# set GOOGLE_API_KEY=tu_api_key
# python eval_suite.py --mode live
```

### Paso 3: Analizar logs y regenerar métricas y gráficos
```bash
python log_analyzer.py
```

### Paso 4: Abrir el Dashboard Interactivo en Streamlit
```bash
streamlit run dashboard.py
```
El navegador abrirá automáticamente el panel en `http://localhost:8501` con filtros por escenario, KPIs en vivo, inspector de trazas y auditoría de anomalías.

---

## 6. Referencias (Norma APA 7ª edición)

- Biblioteca Nacional del Congreso de Chile. (1999). *Ley N° 19.628 sobre protección de la vida privada*. https://www.bcn.cl/leychile/navegar?idNorma=141599
- Biblioteca Nacional del Congreso de Chile. (2024). *Ley N° 21.719 que regula la protección y el tratamiento de los datos personales y crea la Agencia de Protección de Datos Personales*. https://www.bcn.cl/leychile/
- Chase, H. (2022). *LangChain: Building applications with LLMs through composability* [Software]. GitHub. https://github.com/langchain-ai/langchain
- ChileAtiende. (2026). *Portal de trámites y beneficios del Estado de Chile*. https://www.chileatiende.gob.cl/
- Chroma Team. (2024). *Chroma: The AI-native open-source embedding database* [Software]. https://www.trychroma.com/
- Ministerio de Ciencia, Tecnología, Conocimiento e Innovación. (2024). *Política Nacional de Inteligencia Artificial (Actualización 2024)*. Gobierno de Chile. https://www.minciencia.gob.cl/
- OWASP Foundation. (2025). *OWASP Top 10 for Large Language Model Applications (v2.0)*. https://genai.owasp.org/
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *Proceedings of EMNLP-IJCNLP*, 3982–3992. https://doi.org/10.18653/v1/D19-1410
- Streamlit Inc. (2024). *Streamlit: A faster way to build and share data apps* [Software]. https://streamlit.io/
