from datetime import datetime, timedelta

import pytest

from src import config
from src.auth import razorpay_client as rzp
from src.auth.service import (
    AuthError,
    activate_subscription,
    authenticate,
    days_remaining,
    ensure_default_accounts,
    has_active_access,
    hash_password,
    register_business,
    verify_password,
)
from src.storage.repository import Repository


def test_password_hashing_and_verification():
    h = hash_password("secret123")
    assert h.startswith("pbkdf2_sha256$")
    assert verify_password("secret123", h)
    assert not verify_password("wrong", h)
    with pytest.raises(AuthError):
        hash_password("123")


def test_default_accounts_and_role_authentication():
    repo = Repository(":memory:")
    ensure_default_accounts(repo)

    admin = authenticate(repo, "admin@freshchain.ai", "admin123", expected_role="admin")
    assert admin is not None and has_active_access(admin)
    assert authenticate(repo, "admin@freshchain.ai", "admin123", expected_role="business") is None

    biz = authenticate(repo, "owner@freshmart.com", "business123", expected_role="business")
    assert biz is not None and not has_active_access(biz)


def test_register_business_pricing_and_subscription_activation():
    repo = Repository(":memory:")
    ensure_default_accounts(repo)

    user = register_business(repo, "shop@example.com", "Aryan", "FreshStop", "pass1234")
    assert user["role"] == "business" and not has_active_access(user)
    with pytest.raises(AuthError):
        register_business(repo, "shop@example.com", "Aryan", "FreshStop", "pass1234")

    repo.set_plan_prices(1499.0, 14999.0)
    prices = repo.get_plan_prices()
    assert prices == {"monthly_inr": 1499.0, "yearly_inr": 14999.0}

    now = datetime(2026, 11, 28, 12, 0, 0)
    updated = activate_subscription(
        repo, user["id"], "monthly", prices["monthly_inr"],
        "order_test_1", "pay_test_1", "sig_1", mode="test", now=now,
    )
    assert has_active_access(updated, now=now)
    assert updated["subscription_plan"] == "monthly"
    assert days_remaining(updated, now=now) == 30
    assert not has_active_access(updated, now=now + timedelta(days=31))

    payments = repo.list_payments(user_id=user["id"])
    assert len(payments) == 1 and payments[0]["amount_inr"] == 1499.0 and payments[0]["mode"] == "test"


def test_razorpay_signature_and_order_creation(monkeypatch):
    secret = "test_secret_key"
    sig = rzp.sign_test_payment("order_abc", "pay_xyz", secret)
    assert rzp.verify_signature("order_abc", "pay_xyz", sig, secret)
    assert not rzp.verify_signature("order_abc", "pay_xyz", "bad_sig", secret)

    class FakeResp:
        status_code = 200
        def json(self):
            return {"id": "order_RzpTest123", "amount": 99900, "currency": "INR"}

    monkeypatch.setattr(rzp.requests, "post", lambda *a, **k: FakeResp())
    out = rzp.create_test_order(999.0, "rcpt_1", settings=config.RazorpaySettings("rzp_test_123", secret))
    assert out["ok"] and out["order_id"] == "order_RzpTest123" and out["amount_paise"] == 99900
