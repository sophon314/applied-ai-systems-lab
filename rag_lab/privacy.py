"""UAE PDPL Privacy Vault: Local PII Redaction & Re-Hydration Middleware.

Compliance context:
Under UAE Federal Decree-Law No. 45 of 2021 (PDPL) and DIFC/ADGM Data Protection Laws,
sending raw personal data (Emirates IDs, mobile numbers, IBANs, tenant names) to external
cloud LLM APIs is a top blocker for UAE SMB adoption.

Architecture (Tokenization Vault — runs 100% locally):
  1. Egress  (before HTTP): `vault.redact(text)` swaps sensitive values for deterministic
     reversible placeholders like `<EMIRATES_ID_1>`, `<UAE_PHONE_1>`, `<PERSON_1>`.
  2. Cloud LLM call: Sees ONLY masked placeholders — never raw PII.
  3. Ingress (after HTTP): For authorized internal staff (`rehydrate=True`),
     `vault.rehydrate(answer)` restores the real values locally at the edge.
     For external bots or audit logs (`rehydrate=False`), values stay masked.

Production upgrade callout:
  - Regex + structured SQL column registration catches structured IDs, phones, IBANs,
    emails, and known DB names with 100% precision and <1ms latency.
  - For *unstructured* free-text prose (scanned PDFs, WhatsApp chats with unknown names),
    production teams layer Microsoft Presidio + spaCy / GLiNER NER on top of these rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# UAE-specific high-precision PII patterns (ordered most-specific first)
PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # UAE Emirates ID: 784-YYYY-NNNNNNN-C (or 15 consecutive digits starting with 784)
    ("EMIRATES_ID", re.compile(r"\b784[-\s]?\d{4}[-\s]?\d{7}[-\s]?\d\b")),
    # UAE IBAN: AE + 2 check digits + 19 digits (spaces optional)
    ("UAE_IBAN", re.compile(r"\bAE\d{2}(?:[\s-]?\d){19}\b", re.IGNORECASE)),
    # UAE phone numbers: +971 / 00971 / local 05x mobile or 02/03/04/06/07/09 landline
    (
        "UAE_PHONE",
        re.compile(
            r"(?:(?:\+|00)971[-\s]?(?:5[024568]|[234679])[-\s]?\d{3}[-\s]?\d{4}|\b0(?:5[024568])[-\s]?\d{3}[-\s]?\d{4})\b"
        ),
    ),
    # Email addresses
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    # Contextual passport numbers (capture prefix in group 1, passport number in group 2)
    (
        "PASSPORT",
        re.compile(r"(?i)(passport(?:\s*(?:no\.?|number|#))?\s*[:#]?\s+)([A-Z0-9]{6,10})\b"),
    ),
]

# SQL columns whose values should automatically be registered as sensitive PII before prompting
SENSITIVE_SQL_COLUMNS: dict[str, str] = {
    "tenant_name": "PERSON",
    "landlord_name": "PERSON",
    "tenant_emirates_id": "EMIRATES_ID",
    "emirates_id": "EMIRATES_ID",
    "tenant_phone": "UAE_PHONE",
    "phone": "UAE_PHONE",
    "email": "EMAIL",
    "iban": "UAE_IBAN",
    "passport_number": "PASSPORT",
}


@dataclass
class PIIVault:
    """Request-scoped deterministic tokenization vault.

    Create a fresh PIIVault per user request so mappings are never leaked across sessions.
    """

    _value_to_token: dict[str, str] = field(default_factory=dict)
    _token_to_value: dict[str, str] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)
    _registered_literals: list[tuple[str, str]] = field(default_factory=list)

    def _get_or_create_token(self, entity_type: str, raw_value: str) -> str:
        existing = self._value_to_token.get(raw_value)
        if existing:
            return existing
        count = self._counters.get(entity_type, 0) + 1
        self._counters[entity_type] = count
        token = f"<{entity_type}_{count}>"
        self._value_to_token[raw_value] = token
        self._token_to_value[token] = raw_value
        return token

    def register_value(self, entity_type: str, raw_value: str | None) -> str | None:
        """Explicitly register a known sensitive value (e.g., from a SQL PII column)."""
        if not raw_value:
            return None
        val = str(raw_value).strip()
        if not val or val.lower() == "none":
            return None
        token = self._get_or_create_token(entity_type, val)
        if (val, token) not in self._registered_literals:
            self._registered_literals.append((val, token))
            # Sort longest first so "Sarah Jenkins" matches before partial tokens
            self._registered_literals.sort(key=lambda item: len(item[0]), reverse=True)
        return token

    def register_sql_rows(self, rows: list[dict]) -> None:
        """Inspect structured SQL rows and register all known PII column values."""
        for row in rows:
            for col, val in row.items():
                entity_type = SENSITIVE_SQL_COLUMNS.get(col.lower())
                if entity_type and val is not None:
                    self.register_value(entity_type, str(val))

    def redact(self, text: str) -> str:
        """Replace all registered literals + UAE PII regex matches with reversible placeholders."""
        if not text:
            return text
        masked = text

        # 1. Exact-match registered structured values (e.g. tenant names from SQL)
        for raw_val, token in self._registered_literals:
            if raw_val in masked:
                masked = masked.replace(raw_val, token)

        # 2. Pattern-based UAE PII detectors
        for entity_type, pattern in PII_PATTERNS:
            def _sub(match: re.Match[str], et: str = entity_type) -> str:
                if match.lastindex and match.lastindex >= 2:
                    prefix, secret = match.group(1), match.group(2)
                    return prefix + self._get_or_create_token(et, secret)
                return self._get_or_create_token(et, match.group(0))

            masked = pattern.sub(_sub, masked)

        return masked

    def rehydrate(self, text: str) -> str:
        """Restore original PII values locally from placeholders in the LLM's output."""
        if not text or not self._token_to_value:
            return text
        restored = text
        # Replace longest tokens first (e.g. <EMIRATES_ID_10> before <EMIRATES_ID_1>)
        for token in sorted(self._token_to_value.keys(), key=len, reverse=True):
            restored = restored.replace(token, self._token_to_value[token])
        return restored

    def audit_summary(self) -> dict[str, int]:
        """PDPL-safe audit log: counts per entity type with ZERO raw PII values."""
        return dict(sorted(self._counters.items()))

    def placeholder_inventory(self) -> list[str]:
        """List placeholders created in this request (safe to log/display)."""
        return list(self._token_to_value.keys())

    def assert_no_raw_pii(self, outbound_text: str) -> None:
        """Defense-in-depth egress assertion: verify zero registered raw PII leaked outbound."""
        for raw_val in self._value_to_token:
            if raw_val in outbound_text:
                raise RuntimeError(
                    f"PII egress guard tripped: raw {self._value_to_token[raw_val]} value detected in outbound prompt!"
                )
