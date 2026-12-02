import pandas as pd
import streamlit as st

from src.auth.service import days_remaining, has_active_access
from src.ui import auth_ui, theme
from src.ui.state import get_context

theme.inject_css()
ctx = get_context()
uid = st.session_state.get("auth_user_id")
user = ctx.repo.get_user_by_id(uid) if uid else None
if not user:
    st.warning("Please sign in to view your profile.")
    st.stop()

theme.page_header(
    "Business Profile",
    f"Account details, subscription status, and Razorpay billing history for {user.get('business_name') or user['name']}.",
    eyebrow="Account / Business Profile",
)

if st.session_state.get("payment_just_activated"):
    st.success(st.session_state.pop("payment_just_activated"))

active = has_active_access(user)
rem = days_remaining(user)
payments = ctx.repo.list_payments(user_id=user["id"])
total_paid = sum(p["amount_inr"] for p in payments if p["status"] == "paid")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Business", user.get("business_name") or "-")
k2.metric("Subscription", "Active" if active else user["subscription_status"].title())
k3.metric("Current Plan", (user.get("subscription_plan") or "None").title())
k4.metric("Days Remaining", f"{rem} d" if rem is not None else ("Unlimited" if user["role"] == "admin" else "0 d"))

st.markdown("### Account Details")
c1, c2 = st.columns(2)
with c1:
    st.write(f"**Owner / Manager:** {user['name']}")
    st.write(f"**Email:** {user['email']}")
    st.write(f"**Role:** {user['role'].title()}")
with c2:
    st.write(f"**Member Since:** {user['created_at'][:10]}")
    st.write(f"**Expires At:** {(user.get('subscription_expires_at') or 'N/A')[:19].replace('T', ' ')}")
    st.write(f"**Total Paid (Test Mode):** ₹{total_paid:,.2f}")

st.divider()
st.markdown("### Renew or Upgrade Plan")
auth_ui.render_subscription_checkout(ctx.repo, user, show_header=False)

st.divider()
st.markdown("### Payment History")
if payments:
    df = pd.DataFrame(payments)[["paid_at", "plan", "amount_inr", "currency", "razorpay_order_id", "razorpay_payment_id", "mode", "status"]]
    st.dataframe(df, hide_index=True, use_container_width=True)
else:
    st.info("No payments recorded yet.")
