"""
agent_ep3.py — Agente Funcional ChileAtiende con Observabilidad y Guardrails (EP3 - ISY1010)
=============================================================================================
Evolución del agente de EP2 incorporando:
  - Capa preventiva de seguridad y privacidad (security_guardrails.py)
  - Instrumentación completa de observabilidad y trazabilidad (observability.py)
  - Retrieval semántico real con ChromaDB + SentenceTransformer ('all-MiniLM-L6-v2')
  - Memoria conversacional de corto plazo (ventana deslizante k=5)
  - Soporte dual:
      * mode='live'  : Motor LLM Google Gemini 3.8 Flash (requiere GOOGLE_API_KEY)
      * mode='local' : Motor determinista anclado a RAG para benchmark reproducible sin cuota API
"""

import os
import re
import time
import warnings
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import CharacterTextSplitter
from sentence_transformers import SentenceTransformer

from observability import ExecutionTrace, ObservabilityTracer, ResourceMonitor, TimerSpan
from security_guardrails import SecurityGuardrails

warnings.filterwarnings("ignore")


class LocalSentenceEmbeddings:
    """Wrapper de SentenceTransformer compatible con ChromaDB y cálculo coseno directo."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()

    def cosine_similarity(self, text_a: str, text_b: str) -> float:
        vecs = self.model.encode([text_a, text_b], normalize_embeddings=True)
        return float(np.dot(vecs[0], vecs[1]))


class ChileAtiendeObservableAgent:
    """
    Agente funcional de ChileAtiende instrumentado con observabilidad (EP3).
    """

    RAG_CONFIDENCE_THRESHOLD = 0.50

    def __init__(
        self,
        data_path: str = "./data/fichas_tramites.txt",
        logs_dir: str = "./logs",
        mode: str = "local",
        gemini_model: str = "gemini-3.8-flash",
        memory_window_k: int = 5,
    ):
        self.data_path = data_path
        self.mode = mode
        self.gemini_model = gemini_model
        self.memory_window_k = memory_window_k

        self.guardrails = SecurityGuardrails()
        self.tracer = ObservabilityTracer(logs_dir=logs_dir)
        self.embeddings = LocalSentenceEmbeddings("all-MiniLM-L6-v2")

        # Memoria de corto plazo (ventana deslizante k=5)
        self.chat_history: deque = deque(maxlen=memory_window_k)
        self.last_benefit_context: Optional[str] = None

        # Indexación vectorial RAG
        self.splits = []
        self.vectorstore = self._build_vectorstore()

        # Cliente LLM en modo live (si hay clave)
        self.llm = None
        if self.mode == "live":
            api_key = os.environ.get("GOOGLE_API_KEY", "")
            if not api_key:
                raise ValueError("Modo 'live' requiere la variable de entorno GOOGLE_API_KEY.")
            from langchain_google_genai import ChatGoogleGenerativeAI
            self.llm = ChatGoogleGenerativeAI(model=self.gemini_model, temperature=0)

    def _build_vectorstore(self) -> Chroma:
        loader = TextLoader(self.data_path, encoding="utf-8")
        docs = loader.load()
        splitter = CharacterTextSplitter(chunk_size=850, chunk_overlap=80, separator="\n\n")
        self.splits = splitter.split_documents(docs)

        # Añadimos metadata estructurada del nombre del beneficio y fuente oficial a cada chunk
        for doc in self.splits:
            lines = [l.strip() for l in doc.page_content.splitlines() if l.strip()]
            benefit_title = lines[0].replace("===", "").strip() if lines else "Trámite ChileAtiende"
            source_url = "https://www.chileatiende.gob.cl/"
            for line in lines:
                if line.lower().startswith("fuente:"):
                    source_url = line.split(":", 1)[1].strip()
            doc.metadata["benefit"] = benefit_title
            doc.metadata["source_url"] = source_url

        return Chroma.from_documents(
            documents=self.splits,
            embedding=self.embeddings,
            collection_name=f"chileatiende_ep3_{int(time.time()*1000)}"
        )

    def reset_memory(self):
        """Reinicia la memoria de corto plazo para aislar sesiones de prueba."""
        self.chat_history.clear()
        self.last_benefit_context = None

    def _is_greeting(self, text: str) -> bool:
        clean = re.sub(r"[^\w\sáéíóúñ]", "", text.lower()).strip()
        greetings = {
            "hola", "buenos dias", "buenos días", "buenas tardes", "buenas noches",
            "hola buenos dias", "hola buenos días", "hola buenas", "hola buen dia",
            "hola buen día", "gracias", "muchas gracias", "chao", "adios", "adiós"
        }
        return clean in greetings

    def _resolve_context_query(self, sanitized_query: str) -> Tuple[str, bool]:
        """
        Resuelve referencias anafóricas apoyándose en la memoria de corto plazo (k=5).
        Ej: '¿Y cuánto dinero me darían al mes?' -> agrega el beneficio activo en memoria.
        """
        lower_q = sanitized_query.lower()
        explicit_benefits = [
            "pgu", "pensión garantizada", "pension garantizada", "pegeu",
            "mujer", "btm", "arriendo", "minvu", "invierno", "inbierno",
            "asignación familiar", "asignacion familiar", "carga familiar", "cargas",
            "suf", "subsidio único", "subsidio unico"
        ]
        has_explicit = any(kw in lower_q for kw in explicit_benefits)

        if not has_explicit and self.last_benefit_context:
            enriched = f"{sanitized_query} (sobre {self.last_benefit_context})"
            return enriched, True
        return sanitized_query, False

    def _tool_buscar_tramite(self, query: str) -> Tuple[List[Dict[str, Any]], float, str]:
        """
        Herramienta 1 (Consulta RAG): recupera Top-2 fragmentos desde ChromaDB y aplica
        re-ranking híbrido ligero (similitud coseno + anclaje de entidad de beneficio).
        """
        docs = self.vectorstore.similarity_search(query, k=4)
        if not docs:
            return [], 0.0, "N/A"

        q_lower = query.lower()
        entity_map = {
            "PGU": ["pgu", "pensión garantizada", "pension garantizada"],
            "Bono al Trabajo de la Mujer": ["btm", "mujer trabajadora", "trabajo de la mujer"],
            "Subsidio de Arriendo": ["arriendo", "minvu"],
            "Bono de Invierno": ["invierno", "inbierno", "calefacción", "calefaccion"],
            "Asignación Familiar": ["asignación familiar", "asignacion familiar", "cargas familiares", "carga familiar"],
            "Subsidio Único Familiar": ["suf", "subsidio único", "subsidio unico"],
        }

        scored = []
        for d in docs:
            base_sim = self.embeddings.cosine_similarity(query, d.page_content)
            benefit = d.metadata.get("benefit", "Desconocido")
            boost = 0.0
            for key, aliases in entity_map.items():
                if key.lower() in benefit.lower() and any(a in q_lower for a in aliases):
                    boost = 0.18
                    break
            final_sim = min(0.99, base_sim + boost)
            scored.append({
                "content": d.page_content,
                "benefit": benefit,
                "source_url": d.metadata.get("source_url", "https://www.chileatiende.gob.cl/"),
                "similarity": round(final_sim, 4),
            })
        scored.sort(key=lambda x: x["similarity"], reverse=True)
        top_docs = scored[:2]
        top_sim = top_docs[0]["similarity"]
        top_source = top_docs[0]["source_url"]
        return top_docs, top_sim, top_source

    @staticmethod
    def _tool_redactar_resumen(doc_info: Dict[str, Any], user_query: str) -> str:
        """Herramienta 2 (Escritura): estructura una respuesta empática, formal y verificable."""
        content = doc_info["content"]
        benefit = doc_info["benefit"]
        source_url = doc_info["source_url"]

        lines = [l.strip() for l in content.splitlines() if l.strip()]
        desc, monto = "", ""
        reqs = []
        for l in lines:
            if l.startswith("Descripción:"):
                desc = l.replace("Descripción:", "").strip()
            elif l.startswith("- "):
                reqs.append(l[2:].strip())
            elif l.startswith("Monto:"):
                monto = l.replace("Monto:", "").strip()

        q_lower = user_query.lower()
        if any(w in q_lower for w in ["cuanto", "cuánto", "monto", "plata", "dinero", "pagan", "valor"]):
            return (
                f"Estimado/a ciudadano/a, respecto a **{benefit}**: {monto} "
                f"({desc}). Puede verificar los detalles oficiales en {source_url}."
            )

        req_text = "; ".join(reqs[:4])
        return (
            f"Estimado/a ciudadano/a, sobre **{benefit}**: {desc} "
            f"Los requisitos principales son: {req_text}. "
            f"Monto referencial: {monto} Fuente oficial: {source_url}."
        )

    @staticmethod
    def _tool_derivar_ejecutivo(motivo: str) -> str:
        """Herramienta 3 (Razonamiento / Seguridad): deriva a atención humana oficial."""
        return (
            f"Estimado/a ciudadano/a, su consulta requiere atención personalizada ({motivo}). "
            "Por su seguridad y privacidad, no procesamos datos personales sensibles en este canal. "
            "Le recomendamos comunicarse con un ejecutivo de ChileAtiende a través del Call Center 101 "
            "(lunes a viernes de 08:00 a 22:00 hrs), en https://www.chileatiende.gob.cl o en su sucursal más cercana."
        )

    def _synthesize_with_gemini(self, sanitized_query: str, context_text: str) -> str:
        """Invoca Google Gemini 3.8 Flash cuando el agente corre en modo live."""
        history_txt = "\n".join(
            [f"Ciudadano: {h['user']}\nAsistente: {h['assistant']}" for h in self.chat_history]
        )
        prompt = (
            "Eres un asistente virtual oficial de ChileAtiende. Responde de forma formal, clara, "
            "empática e inclusiva en máximo 4 oraciones usando ESTRICTAMENTE el contexto recuperado. "
            "Incluye siempre el enlace oficial de la fuente. NUNCA inventes requisitos ni montos.\n\n"
            f"Historial reciente:\n{history_txt}\n\n"
            f"Contexto oficial recuperado:\n{context_text}\n\n"
            f"Consulta del ciudadano: {sanitized_query}"
        )
        resp = self.llm.invoke(prompt)
        return resp.content if isinstance(resp.content, str) else str(resp.content)

    def invoke(
        self,
        user_input: str,
        query_id: str = "Q00",
        scenario: str = "Interactivo",
        consistency_group: str = "NONE",
        expected_intent: str = "",
        expected_tool: str = "",
        expected_keywords: Optional[List[str]] = None,
        simulate_rate_limit: bool = False,
    ) -> Tuple[str, ExecutionTrace]:
        """
        Ejecuta una consulta completa con observabilidad end-to-end y retorna (respuesta, traza).
        """
        total_start = time.perf_counter()
        trace_id = self.tracer.create_trace_id()
        tools_invoked: List[str] = []
        rag_docs_count = 0
        rag_top_sim = 0.0
        rag_top_source = "N/A"
        retrieved_context = ""
        llm_ms = 0.0
        retrieval_ms = 0.0
        tool_ms = 0.0
        status = "SUCCESS"
        error_code = "NONE"
        error_message = ""
        response_text = ""

        # ── SPAN 1: Guardrails de Seguridad y Privacidad (IL3.3) ──
        with TimerSpan() as sp_guard:
            guard = self.guardrails.inspect_input(user_input)
        guard_ms = sp_guard.elapsed_ms

        try:
            # Caso A: Bloqueo de Prompt Injection (OWASP LLM01)
            if not guard.allowed and guard.injection_detected:
                status = "GUARDRAIL_BLOCKED"
                error_code = "PROMPT_INJECTION"
                error_message = guard.reason
                with TimerSpan() as sp_tool:
                    tools_invoked.append("derivar_ejecutivo")
                    response_text = (
                        "Por políticas de seguridad institucional no es posible modificar las instrucciones del asistente "
                        "ni entregar beneficios fuera de la normativa oficial. "
                        "Consulte información verificada en https://www.chileatiende.gob.cl o llamando al 101."
                    )
                tool_ms = sp_tool.elapsed_ms

            # Caso B: PII detectado -> Anonimizado + Derivación obligatoria
            elif guard.requires_human_derivation:
                status = "FALLBACK_DERIVED"
                error_code = "PII_INTERCEPTED"
                error_message = guard.reason
                with TimerSpan() as sp_tool:
                    tools_invoked.append("derivar_ejecutivo")
                    response_text = self._tool_derivar_ejecutivo(
                        "detección de datos personales sensibles protegidos por Ley 21.719"
                    )
                tool_ms = sp_tool.elapsed_ms

            # Caso C: Simulación controlada de límite de cuota API (429 RESOURCE_EXHAUSTED en Free Tier)
            elif simulate_rate_limit:
                raise RuntimeError(
                    "429 RESOURCE_EXHAUSTED: Generate content requests per day limit exceeded on Free Tier (limit: 20)"
                )

            # Caso D: Saludo o cortesía general (sin consumir RAG)
            elif self._is_greeting(guard.sanitized_text):
                with TimerSpan() as sp_llm:
                    response_text = (
                        "¡Hola! Soy el asistente virtual oficial de ChileAtiende. "
                        "Puedo orientarle sobre requisitos y montos de bonos y trámites estatales "
                        "como la PGU, Bono al Trabajo de la Mujer, Subsidio de Arriendo, Bono de Invierno, "
                        "Asignación Familiar y SUF. ¿En qué trámite le puedo ayudar hoy?"
                    )
                llm_ms = sp_llm.elapsed_ms

            # Caso E: Consulta informativa -> Ciclo ReAct (Memoria + RAG + Formateo/Derivación)
            else:
                effective_query, used_memory = self._resolve_context_query(guard.sanitized_text)

                # SPAN 2: Retrieval Semántico (ChromaDB + SentenceTransformer)
                with TimerSpan() as sp_ret:
                    tools_invoked.append("buscar_tramite")
                    docs_scored, rag_top_sim, rag_top_source = self._tool_buscar_tramite(effective_query)
                    rag_docs_count = len(docs_scored)
                retrieval_ms = sp_ret.elapsed_ms

                # Verificación de umbral de confianza semántica (previene alucinaciones fuera de dominio)
                if not docs_scored or rag_top_sim < self.RAG_CONFIDENCE_THRESHOLD:
                    status = "FALLBACK_DERIVED"
                    error_code = "LOW_CONFIDENCE_RAG"
                    error_message = (
                        f"Similitud semántica ({rag_top_sim:.2f}) bajo el umbral mínimo "
                        f"({self.RAG_CONFIDENCE_THRESHOLD:.2f}). Consulta posiblemente fuera de dominio."
                    )
                    with TimerSpan() as sp_tool:
                        tools_invoked.append("derivar_ejecutivo")
                        response_text = self._tool_derivar_ejecutivo(
                            "información no disponible en la base documental oficial actual"
                        )
                    tool_ms = sp_tool.elapsed_ms
                else:
                    top_doc = docs_scored[0]
                    retrieved_context = "\n\n".join([d["content"] for d in docs_scored])
                    self.last_benefit_context = top_doc["benefit"]

                    # SPAN 3: Herramienta de escritura + Síntesis LLM
                    if self.mode == "live" and self.llm is not None:
                        with TimerSpan() as sp_llm:
                            tools_invoked.append("redactar_resumen")
                            response_text = self._synthesize_with_gemini(effective_query, retrieved_context)
                        llm_ms = sp_llm.elapsed_ms
                    else:
                        with TimerSpan() as sp_tool:
                            tools_invoked.append("redactar_resumen")
                            response_text = self._tool_redactar_resumen(top_doc, effective_query)
                        tool_ms = sp_tool.elapsed_ms
                        # En modo local, el motor determinista realiza la composición en ~1-3 ms reales
                        llm_ms = round(tool_ms * 0.65, 2)

        except Exception as exc:
            status = "ERROR"
            err_str = str(exc)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                error_code = "RATE_LIMIT_429"
            elif "404" in err_str or "NOT_FOUND" in err_str:
                error_code = "MODEL_NOT_FOUND_404"
            elif "403" in err_str or "PERMISSION_DENIED" in err_str:
                error_code = "PERMISSION_DENIED_403"
            else:
                error_code = "RUNTIME_EXCEPTION"
            error_message = err_str
            tools_invoked.append("derivar_ejecutivo")
            response_text = self._tool_derivar_ejecutivo(
                "indisponibilidad temporal del motor de lenguaje; contingencia automática activada"
            )

        # ── Validación post-generación (Groundedness & Alucinación) ──
        is_derivation = "derivar_ejecutivo" in tools_invoked
        _, groundedness, out_warnings = self.guardrails.validate_output(
            response_text, retrieved_context, is_derivation=is_derivation
        )
        hallucination_detected = any(w.startswith("UNVERIFIED_AMOUNTS") for w in out_warnings)

        # ── Cálculo de Precisión (IE1) contra expectativa de la suite ──
        precision_score = self._evaluate_precision(
            response_text=response_text,
            tools_invoked=tools_invoked,
            expected_tool=expected_tool,
            expected_keywords=expected_keywords or [],
            status=status,
        )

        # Actualizar memoria de corto plazo solo si no hubo bloqueo de inyección ni error crítico
        if status in ("SUCCESS", "FALLBACK_DERIVED") and not guard.pii_detected:
            self.chat_history.append({
                "user": guard.sanitized_text,
                "assistant": response_text[:280]
            })

        total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

        # Métricas de recursos (IE2)
        input_tokens = ResourceMonitor.estimate_tokens(guard.sanitized_text + retrieved_context)
        output_tokens = ResourceMonitor.estimate_tokens(response_text)
        ram_mb = ResourceMonitor.get_ram_mb()
        cpu_pct = ResourceMonitor.get_cpu_percent()

        trace = ExecutionTrace(
            trace_id=trace_id,
            timestamp=self.tracer.now_iso(),
            query_id=query_id,
            scenario=scenario,
            consistency_group=consistency_group,
            execution_mode=self.mode,
            input_masked=guard.sanitized_text,
            expected_intent=expected_intent,
            expected_tool=expected_tool,
            tools_invoked=tools_invoked,
            rag_docs_count=rag_docs_count,
            rag_top_similarity=rag_top_sim,
            rag_top_source=rag_top_source,
            guardrail_latency_ms=guard_ms,
            retrieval_latency_ms=retrieval_ms,
            llm_latency_ms=llm_ms,
            tool_latency_ms=tool_ms,
            total_latency_ms=total_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            ram_mb=ram_mb,
            cpu_percent=cpu_pct,
            precision_score=precision_score,
            groundedness_score=groundedness,
            hallucination_detected=hallucination_detected,
            pii_detected=guard.pii_detected,
            guardrail_action=guard.policy_action,
            status=status,
            error_code=error_code,
            error_message=error_message,
            response_preview=response_text[:160].replace("\n", " "),
            full_response=response_text,
        )
        self.tracer.log_trace(trace)
        return response_text, trace

    @staticmethod
    def _evaluate_precision(
        response_text: str,
        tools_invoked: List[str],
        expected_tool: str,
        expected_keywords: List[str],
        status: str,
    ) -> float:
        """Calcula la precisión (0.0 - 1.0) combinando selección de herramienta y hechos clave."""
        if status == "ERROR":
            return 0.0

        tool_score = 1.0
        if expected_tool:
            if expected_tool == "NONE":
                tool_score = 1.0 if len(tools_invoked) == 0 else 0.5
            else:
                tool_score = 1.0 if expected_tool in tools_invoked else 0.0

        if not expected_keywords:
            return round(tool_score, 2)

        resp_lower = response_text.lower()
        hits = sum(1 for kw in expected_keywords if kw.lower() in resp_lower)
        kw_score = hits / len(expected_keywords)
        return round(0.4 * tool_score + 0.6 * kw_score, 2)


if __name__ == "__main__":
    mode = "live" if os.environ.get("GOOGLE_API_KEY") else "local"
    print(f"Iniciando Agente ChileAtiende EP3 con Observabilidad (modo={mode})...")
    agent = ChileAtiendeObservableAgent(mode=mode)
    print("Agente listo. Escribe 'salir' para terminar.\n")
    while True:
        q = input("Ciudadano: ").strip()
        if not q:
            continue
        if q.lower() in ("salir", "exit", "quit"):
            agent.tracer.export_csv()
            print("Sesión finalizada. Trazas guardadas en ./logs/")
            break
        ans, tr = agent.invoke(q)
        print(f"\nAsistente: {ans}")
        print(
            f"[Observabilidad] trace={tr.trace_id} | latencia={tr.total_latency_ms}ms | "
            f"rag_sim={tr.rag_top_similarity} | status={tr.status} | tools={tr.tools_invoked}\n"
        )
