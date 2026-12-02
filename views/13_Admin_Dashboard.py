from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st

from src import config
from src.auth.service import PLAN_DAYS, activate_subscription, has_active_access
from src.ui import theme
from src.ui.state import get_context

theme.inject_css()
ctx = get_context()
uid = st.session_state.get("auth_user_id")
user = ctx.repo.get_user_by_id(uid) if uid else None
if not user or user.get("role") != "admin":
    theme.empty_state("Admin access required", "Sign in with an administrator account to view platform earnings and pricing controls.")
    st.stop()

theme.page_header(
    "Admin Dashboard",
    "Platform earnings, subscriber analytics, business account management, and subscription pricing controls.",
    eyebrow="Platform Admin / Revenue & Users",
)

businesses = ctx.repo.list_users(role="business")
payments = ctx.repo.list_payments()
prices = ctx.repo.get_plan_prices()
rzp_cfg = config.razorpay_settings()

total_revenue = sum(p["amount_inr"] for p in payments if p["status"] == "paid")
active_biz = sum(1 for b in businesses if has_active_access(b))
total_biz = len(businesses)
conv_rate = (active_biz / total_biz * 100.0) if total_biz else 0.0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Earnings", f"₹{total_revenue:,.0f}")
k2.metric("Active Subscribers", f"{active_biz} / {total_biz}")
k3.metric("Paid Transactions", f"{len(payments)}")
k4.metric("Conversion Rate", f"{conv_rate:.0f}%")
k5.metric("Razorpay Mode", "Test Mode" if rzp_cfg.is_test_mode else ("Configured" if rzp_cfg.enabled else "Not Set"))

st.divider()
st.markdown("### Subscription Pricing (Decided by Admin)")
with st.form("admin_pricing_form"):
    p1, p2, p3 = st.columns([2, 2, 1.5])
    with p1:
        new_monthly = st.number_input("Monthly Plan Price (INR ₹)", min_value=1.0, max_value=1_000_000.0, value=float(prices["monthly_inr"]), step=50.0)
    with p2:
        new_yearly = st.number_input("Yearly Plan Price (INR ₹)", min_value=1.0, max_value=5_000_000.0, value=float(prices["yearly_inr"]), step=100.0)
    with p3:
        st.write("")
        save_prices = st.form_submit_button("Update Prices", type="primary", use_container_width=True)
if save_prices:
    ctx.repo.set_plan_prices(new_monthly, new_yearly)
    st.success(f"Updated subscription prices: Monthly ₹{new_monthly:,.0f}, Yearly ₹{new_yearly:,.0f}.")
    st.rerun()

with st.expander("Razorpay Test Mode API Keys"):
    st.caption("Update your Razorpay Test Key ID and Key Secret if your test keys were rotated or deactivated.")
    with st.form("admin_rzp_keys"):
        rk1, rk2 = st.columns(2)
        new_kid = rk1.text_input("Razorpay Key ID", value=rzp_cfg.key_id, placeholder="rzp_test_...")
        new_ksec = rk2.text_input("Razorpay Key Secret", value=rzp_cfg.key_secret, type="password")
        save_rzp = st.form_submit_button("Save Razorpay Keys")
    if save_rzp:
        import os
        os.environ["RAZORPAY_KEY_ID"] = new_kid.strip()
        os.environ["RAZORPAY_KEY_SECRET"] = new_ksec.strip()
        env_path = config.ROOT / ".env"
        lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
        kept = [ln for ln in lines if not ln.startswith("RAZORPAY_KEY_ID=") and not ln.startswith("RAZORPAY_KEY_SECRET=")]
        kept += [f"RAZORPAY_KEY_ID={new_kid.strip()}", f"RAZORPAY_KEY_SECRET={new_ksec.strip()}"]
        env_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
        st.success("Razorpay Test Mode keys updated.")
        st.rerun()

st.divider()
st.markdown("### Earnings & Subscriber Visualizations")
v1, v2 = st.columns(2)
with v1:
    if payments:
        pdf = pd.DataFrame(payments)
        pdf["date"] = pd.to_datetime(pdf["paid_at"]).dt.date
        daily = pdf.groupby("date", as_index=False)["amount_inr"].sum()
        fig_rev = px.bar(daily, x="date", y="amount_inr", title="Earnings Over Time (INR ₹)",
                         color_discrete_sequence=[theme.ACCENT], labels={"date": "Date", "amount_inr": "Earnings (₹)"})
        fig_rev.update_layout(paper_bgcolor=theme.PAPER, plot_bgcolor=theme.SURFACE, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_rev, use_container_width=True)
    else:
        st.info("No payment transactions yet. Earnings over time will appear here once a business subscribes.")

with v2:
    if payments:
        pdf = pd.DataFrame(payments)
        by_plan = pdf.groupby("plan", as_index=False).agg(earnings=("amount_inr", "sum"), count=("id", "count"))
        fig_plan = px.pie(by_plan, names="plan", values="earnings", hole=0.45, title="Revenue Share by Plan",
                          color_discrete_sequence=[theme.ACCENT, theme.STEEL])
        fig_plan.update_layout(paper_bgcolor=theme.PAPER, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_plan, use_container_width=True)
    else:
        st.info("No plan revenue data yet.")

v3, v4 = st.columns(2)
with v3:
    if businesses:
        bdf = pd.DataFrame(businesses)
        bdf["effective_status"] = [
            "Active" if has_active_access(b) else ("Expired" if b["subscription_status"] == "active" else b["subscription_status"].title())
            for b in businesses
        ]
        sc = bdf.groupby("effective_status", as_index=False).size().rename(columns={"size": "businesses", "effective_status": "status"})
        fig_stat = px.bar(sc, x="status", y="businesses", title="Business Accounts by Status",
                          color="status", color_discrete_map={"Active": theme.OK, "Pending": theme.WARN, "Expired": theme.CRIT})
        fig_stat.update_layout(paper_bgcolor=theme.PAPER, plot_bgcolor=theme.SURFACE, showlegend=False, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_stat, use_container_width=True)
    else:
        st.info("No business accounts registered yet.")

with v4:
    if payments:
        pdf = pd.DataFrame(payments)
        top_biz = pdf.groupby(["business_name", "email"], as_index=False)["amount_inr"].sum().sort_values("amount_inr", ascending=False).head(8)
        top_biz["label"] = top_biz["business_name"].where(top_biz["business_name"] != "", top_biz["email"])
        fig_top = px.bar(top_biz, x="amount_inr", y="label", orientation="h", title="Top Businesses by Revenue (INR ₹)",
                         color_discrete_sequence=[theme.STEEL], labels={"amount_inr": "Total Paid (₹)", "label": "Business"})
        fig_top.update_layout(paper_bgcolor=theme.PAPER, plot_bgcolor=theme.SURFACE, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_top, use_container_width=True)
    else:
        st.info("Top paying businesses will appear here.")

st.divider()
st.markdown("### Business Accounts")
if businesses:
    spent_map = {}
    for p in payments:
        spent_map[p["user_id"]] = spent_map.get(p["user_id"], 0.0) + p["amount_inr"]
    rows = []
    for b in businesses:
        rows.append({
            "id": b["id"],
            "business_name": b["business_name"],
            "owner": b["name"],
            "email": b["email"],
            "status": "Active" if has_active_access(b) else b["subscription_status"].title(),
            "plan": b["subscription_plan"] or "-",
            "expires_at": (b["subscription_expires_at"] or "-")[:10],
            "total_paid_inr": spent_map.get(b["id"], 0.0),
            "joined": b["created_at"][:10],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    with st.expander("Manage a business subscription manually"):
        biz_opts = {f"{b['business_name']} ({b['email']})": b for b in businesses}
        sel_label = st.selectbox("Select business", list(biz_opts.keys()))
        sel_biz = biz_opts[sel_label]
        m1, m2, m3 = st.columns(3)
        with m1:
            if st.button("Grant 30-Day Monthly Access", use_container_width=True):
                activate_subscription(ctx.repo, sel_biz["id"], "monthly", 0.0, f"admin_grant_{datetime.now().strftime('%Y%m%d%H%M%S')}", "admin_manual", "admin", mode="admin_grant")
                st.success(f"Activated 30-day access for {sel_biz['email']}.")
                st.rerun()
        with m2:
            if st.button("Grant 365-Day Yearly Access", use_container_width=True):
                activate_subscription(ctx.repo, sel_biz["id"], "yearly", 0.0, f"admin_grant_{datetime.now().strftime('%Y%m%d%H%M%S')}", "admin_manual", "admin", mode="admin_grant")
                st.success(f"Activated 365-day access for {sel_biz['email']}.")
                st.rerun()
        with m3:
            if st.button("Revoke / Pause Access", use_container_width=True):
                ctx.repo.update_subscription(sel_biz["id"], "pending", None, None)
                st.warning(f"Paused subscription for {sel_biz['email']}.")
                st.rerun()

st.divider()
st.markdown("### All Transactions Ledger")
if payments:
    tdf = pd.DataFrame(payments)[["paid_at", "business_name", "email", "plan", "amount_inr", "razorpay_order_id", "razorpay_payment_id", "mode", "status"]]
    st.dataframe(tdf, hide_index=True, use_container_width=True)
else:
    st.info("No transactions recorded yet.")
