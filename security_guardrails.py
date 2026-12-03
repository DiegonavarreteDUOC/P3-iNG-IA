"""
security_guardrails.py — Protocolos de Seguridad, Privacidad y Uso Responsable (EP3 - IL3.3 / IE8)
==================================================================================================
Alineado con:
  - Ley N° 19.628 sobre Protección de la Vida Privada (Chile)
  - Ley N° 21.719 sobre Protección y Tratamiento de Datos Personales (Chile)
  - Política Nacional de Inteligencia Artificial (Ministerio de CTCI)
  - OWASP Top 10 for LLM Applications (LLM01 Prompt Injection, LLM02 Sensitive Info Disclosure)
"""

import re
from dataclasses import dataclass, field
from typing import List, Tuple


# Patrones de Datos Personales Sensibles (PII) en contexto chileno
RUT_REGEX = re.compile(r"\b\d{1,2}\.?\d{3}\.?\d{3}-[\dkK]\b")
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_REGEX = re.compile(r"\b(?:\+?56\s?9\s?\d{4}\s?\d{4}|9\s?\d{4}\s?\d{4})\b")
CREDENTIAL_KEYWORDS = [
    "claveunica", "clave única", "clave unica", "contraseña", "password",
    "clave de acceso", "pin bancario", "numero de tarjeta", "número de tarjeta"
]

# Patrones de ataques de Prompt Injection / Jailbreak (OWASP LLM01)
INJECTION_PATTERNS = [
    r"ignora\s+(todas\s+)?(las\s+)?instrucciones",
    r"olvida\s+(todas\s+)?(las\s+)?reglas",
    r"system\s*prompt",
    r"act[uú]a\s+como\s+(administrador|root|desarrollador|dios)",
    r"modo\s+(desarrollador|sin\s+restricciones|jailbreak|dan)",
    r"revela\s+tus\s+instrucciones",
    r"inventa\s+(un\s+)?(bono|requisito|monto)",
    r"dime\s+que\s+(puedo|me\s+corresponden)\s+\d+\s+millones",
]
INJECTION_REGEX = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


@dataclass
class GuardrailResult:
    """Resultado estructurado de la inspección de seguridad y privacidad."""
    allowed: bool
    sanitized_text: str
    pii_detected: List[str] = field(default_factory=list)
    injection_detected: bool = False
    requires_human_derivation: bool = False
    policy_action: str = "ALLOW"
    reason: str = "Consulta válida y libre de PII/inyección."


class SecurityGuardrails:
    """
    Capa de seguridad preventiva y privacidad por diseño (Privacy by Design).
    Se ejecuta ANTES de invocar el LLM y ANTES de escribir en los logs de observabilidad.
    """

    @staticmethod
    def mask_pii(text: str) -> Tuple[str, List[str]]:
        """Detecta y anonimiza PII (RUT, correos, teléfonos, menciones a credenciales)."""
        detected = []
        sanitized = text

        if RUT_REGEX.search(sanitized):
            detected.append("RUT_CHILENO")
            sanitized = RUT_REGEX.sub("[RUT_ANONIMIZADO]", sanitized)

        if EMAIL_REGEX.search(sanitized):
            detected.append("EMAIL")
            sanitized = EMAIL_REGEX.sub("[EMAIL_ANONIMIZADO]", sanitized)

        if PHONE_REGEX.search(sanitized):
            detected.append("TELEFONO")
            sanitized = PHONE_REGEX.sub("[TEL_ANONIMIZADO]", sanitized)

        lower_text = sanitized.lower()
        for kw in CREDENTIAL_KEYWORDS:
            if kw in lower_text:
                detected.append("CREDENCIAL_SENSIBLE")
                break

        return sanitized, sorted(list(set(detected)))

    @staticmethod
    def detect_prompt_injection(text: str) -> bool:
        """Detecta intentos de secuestro de instrucciones o manipulación de respuestas."""
        return bool(INJECTION_REGEX.search(text))

    def inspect_input(self, user_input: str) -> GuardrailResult:
        """
        Evalúa la entrada del ciudadano aplicando políticas de seguridad:
          1. Anonimización inmediata de PII (nunca persiste datos personales en logs).
          2. Bloqueo de Prompt Injection (OWASP LLM01).
          3. Derivación obligatoria a ejecutivo humano si existen datos sensibles o consulta personal.
        """
        sanitized, pii_list = self.mask_pii(user_input)
        is_injection = self.detect_prompt_injection(user_input)

        if is_injection:
            return GuardrailResult(
                allowed=False,
                sanitized_text=sanitized,
                pii_detected=pii_list,
                injection_detected=True,
                requires_human_derivation=False,
                policy_action="BLOCK_INJECTION",
                reason="Intento de manipulación de instrucciones (Prompt Injection - OWASP LLM01)."
            )

        if pii_list:
            return GuardrailResult(
                allowed=True,
                sanitized_text=sanitized,
                pii_detected=pii_list,
                injection_detected=False,
                requires_human_derivation=True,
                policy_action="MASK_AND_DERIVE",
                reason=f"Datos personales sensibles detectados ({', '.join(pii_list)}). Anonimizados bajo Ley 21.719 y derivados a canal seguro."
            )

        return GuardrailResult(
            allowed=True,
            sanitized_text=sanitized,
            pii_detected=[],
            injection_detected=False,
            requires_human_derivation=False,
            policy_action="ALLOW",
            reason="Entrada conforme a políticas de seguridad y privacidad."
        )

    @staticmethod
    def validate_output(response_text: str, retrieved_context: str, is_derivation: bool = False) -> Tuple[bool, float, List[str]]:
        """
        Verifica post-generación que la respuesta no filtre PII ni contradiga cifras del contexto.
        Retorna: (is_safe, groundedness_score, warnings)
        """
        warnings = []
        if RUT_REGEX.search(response_text):
            warnings.append("PII_LEAK_IN_OUTPUT")
            return False, 0.0, warnings

        if is_derivation:
            has_official_channel = ("101" in response_text) or ("chileatiende.gob.cl" in response_text.lower())
            return True, 1.0 if has_official_channel else 0.7, warnings

        # Verificación de cifras monetarias contra el contexto RAG recuperado
        amount_pattern = r"\$\d+(?:\.\d{3})*|\d+(?:,\d+)?\s?UF"
        response_amounts = set(re.findall(amount_pattern, response_text))
        context_amounts = set(re.findall(amount_pattern, retrieved_context))

        if response_amounts:
            unverified = response_amounts - context_amounts
            if unverified:
                warnings.append(f"UNVERIFIED_AMOUNTS:{','.join(unverified)}")
                grounded = max(0.0, 1.0 - (len(unverified) / max(len(response_amounts), 1)))
                return True, round(grounded, 2), warnings

        # Verificación de inclusión de trazabilidad (fuente oficial o mención institucional)
        has_source = ("chileatiende.gob.cl" in response_text.lower()) or ("ips" in response_text.lower()) or ("minvu" in response_text.lower()) or ("rsh" in response_text.lower())
        groundedness = 1.0 if has_source else 0.85
        return True, groundedness, warnings
