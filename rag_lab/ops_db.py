"""Structured Operations Database (Rent Roll & Maintenance Tickets) with safe read-only SQL.

Why this exists alongside RAG:
Vector search (RAG) excels at unstructured policies, contracts, and laws, but fails
at counting, filtering dates, joining tables, or inspecting live unit balances.
Real UAE SMB deployments almost always pair a structured SQL database with RAG.

Security pattern:
- Never let an LLM execute arbitrary write SQL.
- Enforce both an application-level SELECT-only guard AND SQLite OS-level `mode=ro`.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .config import DATA_DIR

OPS_DB_PATH = DATA_DIR / "ops.sqlite"

FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)


@dataclass
class SQLQueryResult:
    sql: str
    columns: list[str]
    rows: list[dict]
    row_count: int


SCHEMA_SUMMARY = """SQLite Database: Al Noor Property Management LLC (Live Operations, Reference Date: 2026-12-05)

Table: leases
  - lease_id (TEXT PK): e.g. 'L-101'
  - unit_code (TEXT): e.g. 'MG-1402' (Marina Gate 1402), 'DT-2205', 'PJ-0801', 'JVC-0412', 'BB-1904'
  - community (TEXT): 'Dubai Marina', 'Downtown Dubai', 'Palm Jumeirah', 'JVC', 'Business Bay'
  - master_developer (TEXT): 'Select Group', 'Emaar', 'Nakheel', 'Damac', 'Dubai Properties'
  - tenant_name (TEXT)
  - tenant_emirates_id (TEXT): UAE Emirates ID (PII!)
  - tenant_phone (TEXT): UAE mobile number (PII!)
  - furnished (INTEGER): 1 = furnished, 0 = unfurnished
  - annual_rent_aed (INTEGER): Current annual rent in AED
  - rera_avg_rent_aed (INTEGER): Current RERA Smart Rental Index average market rent in AED
  - security_deposit_aed (INTEGER): Deposit held in AED
  - cheques_count (INTEGER): 1, 2, 4, or 6
  - chiller_free (INTEGER): 1 = chiller-free, 0 = tenant pays district cooling
  - lease_start (TEXT): ISO date 'YYYY-MM-DD'
  - lease_end (TEXT): ISO date 'YYYY-MM-DD'
  - notice_sent_date (TEXT or NULL): Date written rent-increase notice was sent, NULL if not sent
  - landlord_service_charges_paid (INTEGER): 1 = paid/clear, 0 = unpaid arrears

Table: maintenance_tickets
  - ticket_id (TEXT PK): e.g. 'T-501'
  - unit_code (TEXT FK -> leases.unit_code)
  - reported_date (TEXT): ISO date 'YYYY-MM-DD'
  - category (TEXT): 'AC', 'Plumbing', 'Electrical', 'Appliance', 'Cosmetic'
  - description (TEXT)
  - quoted_cost_aed (INTEGER): Vendor repair quote in AED
  - status (TEXT): 'OPEN', 'IN_PROGRESS', 'RESOLVED'
  - season (TEXT): 'SUMMER' (May-Oct) or 'WINTER' (Nov-Apr)
  - vendor_name (TEXT)
"""


def seed_ops_db(db_path: Path = OPS_DB_PATH) -> dict[str, int]:
    """Create and seed realistic Dubai property management records (idempotent)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            DROP TABLE IF EXISTS maintenance_tickets;
            DROP TABLE IF EXISTS leases;

            CREATE TABLE leases (
                lease_id TEXT PRIMARY KEY,
                unit_code TEXT UNIQUE NOT NULL,
                community TEXT NOT NULL,
                master_developer TEXT NOT NULL,
                tenant_name TEXT NOT NULL,
                tenant_emirates_id TEXT NOT NULL,
                tenant_phone TEXT NOT NULL,
                furnished INTEGER NOT NULL,
                annual_rent_aed INTEGER NOT NULL,
                rera_avg_rent_aed INTEGER NOT NULL,
                security_deposit_aed INTEGER NOT NULL,
                cheques_count INTEGER NOT NULL,
                chiller_free INTEGER NOT NULL,
                lease_start TEXT NOT NULL,
                lease_end TEXT NOT NULL,
                notice_sent_date TEXT,
                landlord_service_charges_paid INTEGER NOT NULL
            );

            CREATE TABLE maintenance_tickets (
                ticket_id TEXT PRIMARY KEY,
                unit_code TEXT NOT NULL,
                reported_date TEXT NOT NULL,
                category TEXT NOT NULL,
                description TEXT NOT NULL,
                quoted_cost_aed INTEGER NOT NULL,
                status TEXT NOT NULL,
                season TEXT NOT NULL,
                vendor_name TEXT NOT NULL,
                FOREIGN KEY (unit_code) REFERENCES leases(unit_code)
            );
            """
        )

        # Synthetic Dubai leases anchored to Reference Date 2026-12-05
        # Includes real consulting edge cases:
        # - MG-1402: expires in 67 days (2027-02-10), NO notice sent -> missed 90-day window!
        # - MG-2108: expires in 116 days (2027-03-31), 25% below RERA avg -> 10% cap, still inside notice window!
        # - DT-2205: expires in 140 days (2027-04-24), 15% below RERA avg -> 5% cap, notice not yet sent
        # - PJ-0801: Nakheel unit with unpaid landlord service charges (blocks Move-In NOC!)
        # - JVC-0412: expires in 75 days, notice WAS sent on time (2026-11-10, 100 days prior), 35% below avg -> 15% cap
        leases = [
            (
                "L-101", "MG-1402", "Dubai Marina", "Select Group",
                "Tariq Al Mansoori", "784-1987-4829103-1", "+971-50-412-8891",
                0, 110000, 145000, 5500, 4, 0,
                "2026-02-11", "2027-02-10", None, 1,
            ),
            (
                "L-102", "MG-2108", "Dubai Marina", "Select Group",
                "Elena Petrova", "784-1991-7391042-4", "+971-55-823-1904",
                1, 120000, 160000, 12000, 2, 1,
                "2026-04-01", "2027-03-31", None, 1,
            ),
            (
                "L-103", "DT-2205", "Downtown Dubai", "Emaar",
                "Rohan Mehta", "784-1985-1928374-7", "+971-52-901-4432",
                0, 170000, 200000, 8500, 2, 1,
                "2026-04-25", "2027-04-24", None, 1,
            ),
            (
                "L-104", "PJ-0801", "Palm Jumeirah", "Nakheel",
                "Sarah Jenkins", "784-1989-5501928-2", "+971-58-334-7710",
                1, 260000, 275000, 26000, 1, 0,
                "2026-12-15", "2027-12-14", None, 0,
            ),
            (
                "L-105", "JVC-0412", "JVC", "Dubai Properties",
                "Omar Haddad", "784-1993-6612093-5", "+971-56-771-2093",
                0, 65000, 100000, 3250, 4, 0,
                "2026-02-19", "2027-02-18", "2026-11-10", 1,
            ),
            (
                "L-106", "BB-1904", "Business Bay", "Damac",
                "Priya Nair", "784-1990-8834120-9", "+971-54-619-3302",
                1, 95000, 102000, 9500, 4, 1,
                "2026-06-01", "2027-05-31", None, 1,
            ),
        ]

        tickets = [
            (
                "T-501", "MG-1402", "2026-07-14", "AC",
                "Complete AC compressor failure across living room and master bedroom",
                2200, "OPEN", "SUMMER", "Emirates Rapid MEP LLC",
            ),
            (
                "T-502", "DT-2205", "2026-12-03", "Plumbing",
                "Kitchen sink trap clearing and loose shower hose replacement",
                350, "OPEN", "WINTER", "Al Noor Handyman Team",
            ),
            (
                "T-503", "PJ-0801", "2026-12-04", "Plumbing",
                "Main villa booster pump and pressure vessel replacement",
                6400, "OPEN", "WINTER", "Emirates Rapid MEP LLC",
            ),
            (
                "T-504", "BB-1904", "2026-12-02", "Electrical",
                "Water heater element burned out — no hot water in master bathroom",
                1150, "OPEN", "WINTER", "Gulf Star Technical Services",
            ),
            (
                "T-505", "JVC-0412", "2026-11-28", "Cosmetic",
                "Balcony sliding door alignment and kitchen cabinet hinge tightening",
                280, "IN_PROGRESS", "WINTER", "Al Noor Handyman Team",
            ),
            (
                "T-506", "MG-2108", "2026-10-12", "Appliance",
                "Built-in dishwasher drainage pump replaced (furnished unit)",
                890, "RESOLVED", "SUMMER", "Gulf Star Technical Services",
            ),
        ]

        conn.executemany(
            "INSERT INTO leases VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            leases,
        )
        conn.executemany(
            "INSERT INTO maintenance_tickets VALUES (?,?,?,?,?,?,?,?,?)",
            tickets,
        )
    return {"leases": len(leases), "maintenance_tickets": len(tickets)}


def validate_readonly_sql(sql: str) -> str:
    """Reject non-SELECT, multi-statement, or mutating SQL before execution."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("Empty SQL query.")
    if ";" in cleaned:
        raise ValueError("Multi-statement SQL is prohibited.")
    upper = cleaned.upper()
    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        raise ValueError("Only read-only SELECT / WITH queries are permitted.")
    if FORBIDDEN_SQL_RE.search(cleaned):
        raise ValueError("SQL contains a forbidden mutating or administrative keyword.")
    return cleaned


def execute_readonly_sql(
    sql: str,
    db_path: Path = OPS_DB_PATH,
    max_rows: int = 50,
) -> SQLQueryResult:
    """Execute a validated read-only SQL query against SQLite in OS read-only URI mode."""
    if not db_path.exists():
        raise RuntimeError(f"Operations DB not found at {db_path}. Run `python3 cli.py seed-db` first.")
    safe_sql = validate_readonly_sql(sql)

    # Open strictly read-only at the SQLite driver level as defense-in-depth
    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.execute(safe_sql)
        fetched = cur.fetchmany(max_rows)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = [dict(r) for r in fetched]
        return SQLQueryResult(sql=safe_sql, columns=cols, rows=rows, row_count=len(rows))
    finally:
        conn.close()


def introspect_schema(db_path: Path = OPS_DB_PATH) -> str:
    """Dynamically introspect tables, columns, types, and sample categorical values from SQLite.

    Why? Hardcoding schema descriptions inside prompts rots as soon as a migration adds
    a table or column. Reading `sqlite_master` + `PRAGMA table_info` keeps the router
    in sync automatically (at larger scale, >30 tables, teams index table schemas into
    a dedicated 'schema-RAG' retriever rather than dumping every table).
    """
    if not db_path.exists():
        return "(Operations database not seeded yet — run `python3 cli.py seed-db`)"

    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        lines = ["SQLite Live Tables (introspected dynamically):"]
        for tbl in tables:
            cols = conn.execute(f"PRAGMA table_info({tbl})").fetchall()
            col_desc = ", ".join(f"{c[1]} ({c[2]})" for c in cols)
            count = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            lines.append(f"- {tbl} [{count} rows]: {col_desc}")
            # Include distinct sample values for small low-cardinality text columns (helps SQL WHERE accuracy)
            for c in cols:
                col_name, col_type = c[1], (c[2] or "").upper()
                if col_type == "TEXT" and not any(
                    pii in col_name.lower() for pii in ("emirates_id", "phone", "passport", "iban", "name", "description")
                ):
                    vals = [
                        r[0]
                        for r in conn.execute(
                            f"SELECT DISTINCT {col_name} FROM {tbl} WHERE {col_name} IS NOT NULL LIMIT 8"
                        ).fetchall()
                    ]
                    if 0 < len(vals) <= 6:
                        lines.append(f"    sample {tbl}.{col_name}: {vals}")
        return "\n".join(lines)
    finally:
        conn.close()


def format_sql_table(result: SQLQueryResult) -> str:
    """Render SQLQueryResult as a compact markdown table for LLM grounding & CLI display."""
    if not result.rows:
        return "(0 rows returned)"
    header = "| " + " | ".join(result.columns) + " |"
    sep = "| " + " | ".join("---" for _ in result.columns) + " |"
    lines = [header, sep]
    for row in result.rows:
        vals = [str(row.get(c, "")) for c in result.columns]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)
