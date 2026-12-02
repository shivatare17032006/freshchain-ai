"""SQLite persistence: settings, alert acknowledgements, scenarios, chat sessions, run log.
All SQL uses bound parameters."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from src import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS alert_ack (alert_id TEXT PRIMARY KEY, acknowledged_at TEXT NOT NULL, note TEXT);
CREATE TABLE IF NOT EXISTS scenarios (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, created_at TEXT, params TEXT, results TEXT);
CREATE TABLE IF NOT EXISTS chat_messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, created_at TEXT, role TEXT, content TEXT);
CREATE TABLE IF NOT EXISTS run_log (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, kind TEXT, status TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    business_name TEXT,
    role TEXT NOT NULL DEFAULT 'business',
    password_hash TEXT NOT NULL,
    subscription_status TEXT NOT NULL DEFAULT 'pending',
    subscription_plan TEXT,
    subscription_expires_at TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS payments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    plan TEXT NOT NULL,
    amount_inr REAL NOT NULL,
    currency TEXT NOT NULL DEFAULT 'INR',
    razorpay_order_id TEXT,
    razorpay_payment_id TEXT,
    razorpay_signature TEXT,
    mode TEXT NOT NULL DEFAULT 'test',
    status TEXT NOT NULL DEFAULT 'paid',
    paid_at TEXT NOT NULL
);
"""


class Repository:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or config.DB_PATH)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._mem = sqlite3.connect(":memory:") if str(self.path) == ":memory:" else None
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = self._mem or sqlite3.connect(self.path)
        try:
            yield conn
            conn.commit()
        finally:
            if self._mem is None:
                conn.close()

    @staticmethod
    def _now() -> str:
        return datetime.now().isoformat(timespec="seconds")

    # settings
    def get_setting(self, key, default=None):
        with self._conn() as c:
            r = c.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(r[0]) if r else default

    def set_setting(self, key, value) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                      (key, json.dumps(value)))

    # alerts
    def acknowledge(self, alert_ids, note: str = "") -> None:
        with self._conn() as c:
            c.executemany("INSERT OR REPLACE INTO alert_ack(alert_id, acknowledged_at, note) VALUES(?,?,?)",
                          [(a, self._now(), note) for a in alert_ids])

    def acknowledged_ids(self) -> set:
        with self._conn() as c:
            return {r[0] for r in c.execute("SELECT alert_id FROM alert_ack")}

    # scenarios
    def save_scenario(self, name: str, params: dict, results: dict) -> int:
        with self._conn() as c:
            cur = c.execute("INSERT INTO scenarios(name,created_at,params,results) VALUES(?,?,?,?)",
                            (name, self._now(), json.dumps(params, default=str), json.dumps(results, default=str)))
            return int(cur.lastrowid)

    def list_scenarios(self) -> list:
        with self._conn() as c:
            rows = c.execute("SELECT id,name,created_at,params,results FROM scenarios ORDER BY id DESC").fetchall()
        return [{"id": r[0], "name": r[1], "created_at": r[2], "params": json.loads(r[3]), "results": json.loads(r[4])} for r in rows]

    # chat
    @staticmethod
    def new_session_id() -> str:
        return uuid.uuid4().hex[:12]

    def add_message(self, session_id: str, role: str, content: str) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO chat_messages(session_id,created_at,role,content) VALUES(?,?,?,?)",
                      (session_id, self._now(), role, content))

    def get_messages(self, session_id: str) -> list:
        with self._conn() as c:
            rows = c.execute("SELECT role,content,created_at FROM chat_messages WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
        return [{"role": r[0], "content": r[1], "created_at": r[2]} for r in rows]

    def clear_session(self, session_id: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM chat_messages WHERE session_id=?", (session_id,))

    # run log
    def log_run(self, kind: str, status: str, message: str = "") -> None:
        with self._conn() as c:
            c.execute("INSERT INTO run_log(created_at,kind,status,message) VALUES(?,?,?,?)", (self._now(), kind, status, message[:2000]))

    def recent_runs(self, limit: int = 20) -> list:
        with self._conn() as c:
            rows = c.execute("SELECT created_at,kind,status,message FROM run_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{"created_at": r[0], "kind": r[1], "status": r[2], "message": r[3]} for r in rows]

    # users & subscriptions
    @staticmethod
    def _row_to_user(r) -> dict | None:
        if not r:
            return None
        return {
            "id": r[0], "email": r[1], "name": r[2], "business_name": r[3] or "",
            "role": r[4], "password_hash": r[5], "subscription_status": r[6],
            "subscription_plan": r[7], "subscription_expires_at": r[8], "created_at": r[9],
        }

    def get_user_by_email(self, email: str) -> dict | None:
        with self._conn() as c:
            r = c.execute(
                "SELECT id,email,name,business_name,role,password_hash,subscription_status,subscription_plan,subscription_expires_at,created_at "
                "FROM users WHERE lower(email)=lower(?)", (email.strip(),)
            ).fetchone()
        return self._row_to_user(r)

    def get_user_by_id(self, user_id: int) -> dict | None:
        with self._conn() as c:
            r = c.execute(
                "SELECT id,email,name,business_name,role,password_hash,subscription_status,subscription_plan,subscription_expires_at,created_at "
                "FROM users WHERE id=?", (int(user_id),)
            ).fetchone()
        return self._row_to_user(r)

    def create_user(self, email: str, name: str, business_name: str, role: str, password_hash: str,
                    subscription_status: str = "pending", subscription_plan: str | None = None,
                    subscription_expires_at: str | None = None) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO users(email,name,business_name,role,password_hash,subscription_status,subscription_plan,subscription_expires_at,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (email.strip().lower(), name.strip(), (business_name or "").strip(), role, password_hash,
                 subscription_status, subscription_plan, subscription_expires_at, self._now()),
            )
            return int(cur.lastrowid)

    def list_users(self, role: str | None = None) -> list[dict]:
        q = "SELECT id,email,name,business_name,role,password_hash,subscription_status,subscription_plan,subscription_expires_at,created_at FROM users"
        params: tuple = ()
        if role:
            q += " WHERE role=?"
            params = (role,)
        q += " ORDER BY id DESC"
        with self._conn() as c:
            rows = c.execute(q, params).fetchall()
        return [self._row_to_user(r) for r in rows]

    def update_subscription(self, user_id: int, status: str, plan: str | None, expires_at: str | None) -> None:
        with self._conn() as c:
            c.execute(
                "UPDATE users SET subscription_status=?, subscription_plan=?, subscription_expires_at=? WHERE id=?",
                (status, plan, expires_at, int(user_id)),
            )

    def record_payment(self, user_id: int, plan: str, amount_inr: float, razorpay_order_id: str,
                       razorpay_payment_id: str, razorpay_signature: str, mode: str = "test",
                       status: str = "paid", currency: str = "INR") -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO payments(user_id,plan,amount_inr,currency,razorpay_order_id,razorpay_payment_id,razorpay_signature,mode,status,paid_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (int(user_id), plan, float(amount_inr), currency, razorpay_order_id, razorpay_payment_id,
                 razorpay_signature, mode, status, self._now()),
            )
            return int(cur.lastrowid)

    def list_payments(self, user_id: int | None = None) -> list[dict]:
        q = ("SELECT p.id,p.user_id,u.email,u.name,u.business_name,p.plan,p.amount_inr,p.currency,"
             "p.razorpay_order_id,p.razorpay_payment_id,p.mode,p.status,p.paid_at "
             "FROM payments p LEFT JOIN users u ON p.user_id=u.id")
        params: tuple = ()
        if user_id is not None:
            q += " WHERE p.user_id=?"
            params = (int(user_id),)
        q += " ORDER BY p.id DESC"
        with self._conn() as c:
            rows = c.execute(q, params).fetchall()
        return [
            {"id": r[0], "user_id": r[1], "email": r[2] or "", "name": r[3] or "", "business_name": r[4] or "",
             "plan": r[5], "amount_inr": float(r[6]), "currency": r[7], "razorpay_order_id": r[8] or "",
             "razorpay_payment_id": r[9] or "", "mode": r[10], "status": r[11], "paid_at": r[12]}
            for r in rows
        ]

    def get_plan_prices(self) -> dict:
        saved = self.get_setting("plan_prices") or {}
        return {
            "monthly_inr": float(saved.get("monthly_inr", config.DEFAULT_PLAN_PRICES["monthly_inr"])),
            "yearly_inr": float(saved.get("yearly_inr", config.DEFAULT_PLAN_PRICES["yearly_inr"])),
        }

    def set_plan_prices(self, monthly_inr: float, yearly_inr: float) -> None:
        self.set_setting("plan_prices", {"monthly_inr": float(monthly_inr), "yearly_inr": float(yearly_inr)})
