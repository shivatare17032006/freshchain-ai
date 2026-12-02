"""Authentication and subscription business logic (framework-agnostic, SQLite-backed)."""
from __future__ import annotations

import hashlib
import hmac
import os
import re
from datetime import datetime, timedelta

from src.storage.repository import Repository

_PBKDF2_ITERS = 120_000
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PLAN_DAYS = {"monthly": 30, "yearly": 365}


class AuthError(ValueError):
    pass


def hash_password(password: str, salt: bytes | None = None) -> str:
    if not password or len(password) < 6:
        raise AuthError("Password must be at least 6 characters.")
    s = salt if salt is not None else os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), s, _PBKDF2_ITERS)
    return f"pbkdf2_sha256${s.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, salt_hex, hash_hex = stored.split("$", 2)
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), _PBKDF2_ITERS)
        return hmac.compare_digest(dk.hex(), hash_hex)
    except (ValueError, TypeError):
        return False


def ensure_default_accounts(repo: Repository) -> None:
    """Seed one default Admin and one demo Business account if not already present."""
    if not repo.get_user_by_email("admin@freshchain.ai"):
        repo.create_user(
            email="admin@freshchain.ai",
            name="Platform Admin",
            business_name="FreshChain HQ",
            role="admin",
            password_hash=hash_password("admin123"),
            subscription_status="active",
            subscription_plan="admin",
            subscription_expires_at=None,
        )
    if not repo.list_users(role="business"):
        repo.create_user(
            email="owner@freshmart.com",
            name="Demo Store Owner",
            business_name="FreshMart Demo Store",
            role="business",
            password_hash=hash_password("business123"),
            subscription_status="pending",
            subscription_plan=None,
            subscription_expires_at=None,
        )


def register_business(repo: Repository, email: str, name: str, business_name: str, password: str) -> dict:
    email = (email or "").strip().lower()
    name = (name or "").strip()
    business_name = (business_name or "").strip()
    if not _EMAIL_RE.match(email):
        raise AuthError("Please enter a valid email address.")
    if not name:
        raise AuthError("Please enter your full name.")
    if not business_name:
        raise AuthError("Please enter your business or store name.")
    if repo.get_user_by_email(email):
        raise AuthError("An account with that email already exists.")
    uid = repo.create_user(
        email=email,
        name=name,
        business_name=business_name,
        role="business",
        password_hash=hash_password(password),
        subscription_status="pending",
    )
    return repo.get_user_by_id(uid)


def authenticate(repo: Repository, email: str, password: str, expected_role: str | None = None) -> dict | None:
    user = repo.get_user_by_email((email or "").strip())
    if not user or not verify_password(password or "", user["password_hash"]):
        return None
    if expected_role and user["role"] != expected_role:
        return None
    return user


def has_active_access(user: dict | None, now: datetime | None = None) -> bool:
    if not user:
        return False
    if user.get("role") == "admin":
        return True
    if user.get("subscription_status") != "active":
        return False
    exp = user.get("subscription_expires_at")
    if not exp:
        return True
    try:
        exp_dt = datetime.fromisoformat(exp)
    except ValueError:
        return False
    return exp_dt > (now or datetime.now())


def days_remaining(user: dict | None, now: datetime | None = None) -> int | None:
    if not user or not user.get("subscription_expires_at"):
        return None
    try:
        exp_dt = datetime.fromisoformat(user["subscription_expires_at"])
    except ValueError:
        return None
    delta = (exp_dt - (now or datetime.now())).days
    return max(delta, 0)


def activate_subscription(
    repo: Repository,
    user_id: int,
    plan: str,
    amount_inr: float,
    order_id: str,
    payment_id: str,
    signature: str,
    mode: str = "test",
    now: datetime | None = None,
) -> dict:
    if plan not in PLAN_DAYS:
        raise AuthError(f"Unsupported subscription plan: {plan}")
    user = repo.get_user_by_id(user_id)
    if not user:
        raise AuthError("User account not found.")
    ref = now or datetime.now()
    if user.get("subscription_status") == "active" and user.get("subscription_expires_at"):
        try:
            cur_exp = datetime.fromisoformat(user["subscription_expires_at"])
            if cur_exp > ref:
                ref = cur_exp
        except ValueError:
            pass
    new_exp = (ref + timedelta(days=PLAN_DAYS[plan])).isoformat(timespec="seconds")
    repo.record_payment(
        user_id=user_id,
        plan=plan,
        amount_inr=amount_inr,
        razorpay_order_id=order_id,
        razorpay_payment_id=payment_id,
        razorpay_signature=signature,
        mode=mode,
        status="paid",
    )
    repo.update_subscription(user_id=user_id, status="active", plan=plan, expires_at=new_exp)
    return repo.get_user_by_id(user_id)
