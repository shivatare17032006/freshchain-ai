"""Razorpay Test Mode order creation and HMAC-SHA256 signature verification."""
from __future__ import annotations

import hashlib
import hmac
import uuid

import requests

from src import config


def create_test_order(
    amount_inr: float,
    receipt: str,
    notes: dict | None = None,
    settings: config.RazorpaySettings | None = None,
) -> dict:
    """Create a Razorpay order in Test Mode. Falls back to a local test-order ID if offline."""
    s = settings or config.razorpay_settings()
    amount_paise = int(round(float(amount_inr) * 100))
    if amount_paise < 100:
        return {"ok": False, "error": "Amount must be at least INR 1.00.", "amount_paise": amount_paise}
    if not s.enabled:
        return {
            "ok": False,
            "error": "Razorpay test keys are not configured in .env.",
            "order_id": f"order_sim_{uuid.uuid4().hex[:14]}",
            "amount_paise": amount_paise,
            "currency": "INR",
            "key_id": "",
            "live_api": False,
        }
    try:
        resp = requests.post(
            "https://api.razorpay.com/v1/orders",
            auth=(s.key_id, s.key_secret),
            json={"amount": amount_paise, "currency": "INR", "receipt": receipt[:40], "notes": notes or {}},
            timeout=10,
        )
        if resp.status_code in (200, 201):
            data = resp.json()
            return {
                "ok": True,
                "order_id": data["id"],
                "amount_paise": int(data.get("amount", amount_paise)),
                "currency": data.get("currency", "INR"),
                "key_id": s.key_id,
                "live_api": True,
            }
        err = resp.text[:200]
        return {
            "ok": False,
            "error": f"Razorpay API error (HTTP {resp.status_code}): {err}",
            "order_id": f"order_sim_{uuid.uuid4().hex[:14]}",
            "amount_paise": amount_paise,
            "currency": "INR",
            "key_id": s.key_id,
            "live_api": False,
        }
    except requests.RequestException as exc:
        return {
            "ok": False,
            "error": f"Razorpay API unreachable ({exc}); use Test Mode simulation below.",
            "order_id": f"order_sim_{uuid.uuid4().hex[:14]}",
            "amount_paise": amount_paise,
            "currency": "INR",
            "key_id": s.key_id,
            "live_api": False,
        }


def sign_test_payment(order_id: str, payment_id: str, key_secret: str) -> str:
    msg = f"{order_id}|{payment_id}".encode("utf-8")
    return hmac.new(key_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def verify_signature(order_id: str, payment_id: str, signature: str, key_secret: str) -> bool:
    if not (order_id and payment_id and signature and key_secret):
        return False
    expected = sign_test_payment(order_id, payment_id, key_secret)
    return hmac.compare_digest(expected, signature)
