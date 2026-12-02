"""Streamlit UI components for Login, Sign Up, and Razorpay Test Mode subscription checkout."""
from __future__ import annotations

import json
import uuid

import streamlit as st
import streamlit.components.v1 as components

from src import config
from src.auth import razorpay_client as rzp
from src.auth.service import AuthError, activate_subscription, authenticate, register_business
from src.storage.repository import Repository
from src.ui import theme


def _login_user(user: dict) -> None:
    st.session_state["auth_user_id"] = user["id"]
    st.session_state["auth_role"] = user["role"]


def logout_user() -> None:
    for k in ("auth_user_id", "auth_role", "pending_rzp_order"):
        st.session_state.pop(k, None)


def render_login_gate(repo: Repository) -> None:
    st.markdown(
        '<div style="max-width:760px;margin:1.5rem auto 0;">'
        '<div class="fc-eyebrow">FRESHCHAIN AI · ACCESS PORTAL</div>'
        '<h1 class="fc-title">Sign in to FreshChain AI</h1>'
        '<p class="fc-subtitle">Demand forecasting, inventory replenishment, waste-risk intelligence, and AI Copilot for retail businesses.</p>'
        '<hr class="fc-headrule">'
        '</div>',
        unsafe_allow_html=True,
    )
    _, center, _ = st.columns([1, 2.4, 1])
    with center:
        tab_biz, tab_reg, tab_admin = st.tabs(["Business Login", "Create Business Account", "Admin Login"])

        with tab_biz:
            with st.form("biz_login_form", clear_on_submit=False):
                email = st.text_input("Business Email", placeholder="owner@freshmart.com")
                password = st.text_input("Password", type="password", placeholder="Enter password")
                submit = st.form_submit_button("Sign in as Business", type="primary", use_container_width=True)
            if submit:
                user = authenticate(repo, email, password, expected_role="business")
                if user:
                    _login_user(user)
                    st.rerun()
                else:
                    st.error("Invalid business email or password.")
            theme.banner("<b>Demo Business:</b> <code>owner@freshmart.com</code> &nbsp;/&nbsp; <code>business123</code> (starts pending subscription so you can test Razorpay checkout)")

        with tab_reg:
            with st.form("biz_register_form", clear_on_submit=False):
                name = st.text_input("Owner / Manager Name", placeholder="e.g.Aryan Sharma")
                bname = st.text_input("Business / Store Name", placeholder="e.g. GreenLeaf Supermarket")
                reg_email = st.text_input("Work Email", placeholder="you@yourstore.com")
                reg_pw = st.text_input("Password (min 6 chars)", type="password")
                reg_pw2 = st.text_input("Confirm Password", type="password")
                reg_submit = st.form_submit_button("Create Business Account", type="primary", use_container_width=True)
            if reg_submit:
                if reg_pw != reg_pw2:
                    st.error("Passwords do not match.")
                else:
                    try:
                        user = register_business(repo, reg_email, name, bname, reg_pw)
                        _login_user(user)
                        st.success("Account created! Choose a subscription plan to unlock the platform.")
                        st.rerun()
                    except AuthError as exc:
                        st.error(str(exc))

        with tab_admin:
            with st.form("admin_login_form", clear_on_submit=False):
                a_email = st.text_input("Admin Email", placeholder="admin@freshchain.ai")
                a_pw = st.text_input("Admin Password", type="password", placeholder="Enter admin password")
                a_submit = st.form_submit_button("Sign in as Admin", type="primary", use_container_width=True)
            if a_submit:
                admin = authenticate(repo, a_email, a_pw, expected_role="admin")
                if admin:
                    _login_user(admin)
                    st.rerun()
                else:
                    st.error("Invalid admin credentials.")
            theme.banner("<b>Default Admin:</b> <code>admin@freshchain.ai</code> &nbsp;/&nbsp; <code>admin123</code>")


def handle_razorpay_callback(repo: Repository, user: dict) -> bool:
    """Process Razorpay Checkout redirect query params if present. Returns True if activated."""
    qp = st.query_params
    pay_id = qp.get("rzp_payment_id")
    ord_id = qp.get("rzp_order_id")
    sig = qp.get("rzp_signature")
    plan = qp.get("rzp_plan") or "monthly"
    if not (pay_id and ord_id and sig):
        return False

    settings = config.razorpay_settings()
    prices = repo.get_plan_prices()
    amount = prices["yearly_inr"] if plan == "yearly" else prices["monthly_inr"]

    if rzp.verify_signature(str(ord_id), str(pay_id), str(sig), settings.key_secret):
        activate_subscription(
            repo, user["id"], plan, amount, str(ord_id), str(pay_id), str(sig), mode="test"
        )
        st.session_state.pop("pending_rzp_order", None)
        for k in ("rzp_payment_id", "rzp_order_id", "rzp_signature", "rzp_plan"):
            if k in st.query_params:
                del st.query_params[k]
        st.session_state["payment_just_activated"] = f"{plan.capitalize()} plan activated via Razorpay Test Mode (Payment ID: {pay_id})."
        return True

    for k in ("rzp_payment_id", "rzp_order_id", "rzp_signature", "rzp_plan"):
        if k in st.query_params:
            del st.query_params[k]
    st.error("Razorpay payment signature verification failed.")
    return False


def _render_razorpay_modal(order: dict, user: dict, plan: str, amount_inr: float) -> None:
    """Embed Razorpay Standard Checkout in Test Mode with full height so the modal is never clipped."""
    options = {
        "key": order["key_id"],
        "amount": order["amount_paise"],
        "currency": order.get("currency", "INR"),
        "name": "FreshChain AI",
        "description": f"{plan.capitalize()} Business Subscription (Test Mode)",
        "order_id": order["order_id"],
        "prefill": {"name": user["name"], "email": user["email"]},
        "theme": {"color": theme.ACCENT},
    }
    html = f"""
    <div style="font-family: system-ui, sans-serif; padding: 8px 0;">
      <script src="https://checkout.razorpay.com/v1/checkout.js"></script>
      <div style="display:flex;align-items:center;gap:12px;margin-bottom:8px;">
        <button id="rzp-btn" style="background:{theme.ACCENT};color:#fff;border:none;padding:10px 18px;font-weight:600;border-radius:2px;cursor:pointer;font-size:14px;">
          Open Razorpay Test Checkout (₹{amount_inr:,.0f})
        </button>
        <span id="rzp-status" style="font-size:13px;color:#444;">Opening Razorpay Test Checkout...</span>
      </div>
      <div id="rzp-fallback" style="display:none;padding:10px 12px;background:#eef6ee;border:1px solid #3f6b4f;border-radius:2px;font-size:13px;margin-top:8px;"></div>
      <script>
        var opts = {json.dumps(options)};
        opts.handler = function(response) {{
          document.getElementById('rzp-status').innerText = 'Payment captured! Activating subscription...';
          var params = new URLSearchParams({{
            rzp_payment_id: response.razorpay_payment_id,
            rzp_order_id: response.razorpay_order_id,
            rzp_signature: response.razorpay_signature,
            rzp_plan: {json.dumps(plan)}
          }});
          var targetUrl = window.location.origin + '/?' + params.toString();
          try {{
            if (window.top && window.top !== window) {{
              window.top.location.href = window.top.location.pathname + '?' + params.toString();
              return;
            }}
          }} catch (e) {{}}
          var fb = document.getElementById('rzp-fallback');
          fb.style.display = 'block';
          fb.innerHTML = '<b>Payment succeeded!</b> Payment ID: <code>' + response.razorpay_payment_id + '</code> ' +
            '<a href="' + targetUrl + '" target="_blank" style="margin-left:8px;color:#D9480F;font-weight:600;">Click here to activate your account</a>';
        }};
        opts.modal = {{
          ondismiss: function() {{
            document.getElementById('rzp-status').innerText = 'Checkout closed. Click the button to reopen.';
          }}
        }};
        function launchRzp() {{
          if (typeof Razorpay === 'undefined') {{
            document.getElementById('rzp-status').innerText = 'Razorpay script blocked/offline — use Instant Test Simulation below.';
            return;
          }}
          document.getElementById('rzp-status').innerText = 'Razorpay Test Checkout ready.';
          var rzp1 = new Razorpay(opts);
          rzp1.open();
        }}
        document.getElementById('rzp-btn').onclick = function(e) {{ launchRzp(); e.preventDefault(); }};
        setTimeout(launchRzp, 250);
      </script>
    </div>
    """
    components.html(html, height=680, scrolling=True)


def render_subscription_checkout(repo: Repository, user: dict, show_header: bool = True) -> None:
    prices = repo.get_plan_prices()
    monthly_inr, yearly_inr = prices["monthly_inr"], prices["yearly_inr"]
    settings = config.razorpay_settings()

    if show_header:
        c_head, c_out = st.columns([6, 1])
        with c_head:
            st.markdown(
                f'<div class="fc-eyebrow">BUSINESS SUBSCRIPTION · RAZORPAY TEST MODE</div>'
                f'<h1 class="fc-title">Activate {user.get("business_name") or user["name"]}</h1>'
                f'<p class="fc-subtitle">Signed in as <b>{user["email"]}</b>. Complete a test-mode subscription payment to unlock demand forecasting, inventory optimization, and AI Copilot.</p>'
                f'<hr class="fc-headrule">',
                unsafe_allow_html=True,
            )
        with c_out:
            st.write("")
            if st.button("Sign out", key="paywall_signout", use_container_width=True):
                logout_user()
                st.rerun()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f'<div class="fc-card"><div class="fc-eyebrow">MONTHLY PLAN · 30 DAYS</div>'
            f'<h2 style="margin:.2rem 0;">₹{monthly_inr:,.0f} <span style="font-size:.85rem;color:{theme.MUTED};font-weight:400;">/ month</span></h2>'
            f'<p style="color:{theme.MUTED};font-size:.88rem;">Full access to AI Copilot order advisor, 7/14/28-day forecasts, inventory policy, waste-risk scoring, and exports.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button(f"Select Monthly (₹{monthly_inr:,.0f})", key="btn_sub_monthly", type="primary", use_container_width=True):
            order = rzp.create_test_order(monthly_inr, f"rcpt_m_{user['id']}_{uuid.uuid4().hex[:6]}", {"user_id": user["id"], "plan": "monthly"}, settings)
            st.session_state["pending_rzp_order"] = {"plan": "monthly", "amount_inr": monthly_inr, "order": order}

    with c2:
        yearly_saving = max(0.0, monthly_inr * 12 - yearly_inr)
        save_txt = f"Save ₹{yearly_saving:,.0f}/yr vs monthly" if yearly_saving > 0 else "Best for year-round planning"
        st.markdown(
            f'<div class="fc-card"><div class="fc-eyebrow">YEARLY PLAN · 365 DAYS</div>'
            f'<h2 style="margin:.2rem 0;">₹{yearly_inr:,.0f} <span style="font-size:.85rem;color:{theme.MUTED};font-weight:400;">/ year</span></h2>'
            f'<p style="color:{theme.MUTED};font-size:.88rem;">{save_txt}. Full platform access for all stores and SKUs with priority annual billing.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button(f"Select Yearly (₹{yearly_inr:,.0f})", key="btn_sub_yearly", type="primary", use_container_width=True):
            order = rzp.create_test_order(yearly_inr, f"rcpt_y_{user['id']}_{uuid.uuid4().hex[:6]}", {"user_id": user["id"], "plan": "yearly"}, settings)
            st.session_state["pending_rzp_order"] = {"plan": "yearly", "amount_inr": yearly_inr, "order": order}

    pending = st.session_state.get("pending_rzp_order")
    if pending:
        plan = pending["plan"]
        amt = pending["amount_inr"]
        order = pending["order"]
        st.divider()
        st.markdown(f"### Checkout: {plan.capitalize()} Plan — ₹{amt:,.0f} (Razorpay Test Mode)")
        if order.get("ok"):
            st.caption(f"Razorpay Test Order ID: `{order['order_id']}` · Key: `{order['key_id']}` (no real money is charged)")
            _render_razorpay_modal(order, user, plan, amt)
        else:
            st.warning(
                f"{order.get('error', 'Could not reach Razorpay API.')} "
                "If your Razorpay test key was rotated/deactivated, update it in **Admin Dashboard → Razorpay Test Mode API Keys**, "
                "or click **Simulate Test Payment** below to test the subscription flow right now."
            )

        if st.button("Simulate Test Payment (Instant Sandbox Verification)", key="btn_sim_rzp", use_container_width=False):
            pay_id = f"pay_test_{uuid.uuid4().hex[:14]}"
            ord_id = order["order_id"]
            sig = rzp.sign_test_payment(ord_id, pay_id, settings.key_secret or "test_secret")
            activate_subscription(repo, user["id"], plan, amt, ord_id, pay_id, sig, mode="test")
            st.session_state.pop("pending_rzp_order", None)
            st.session_state["payment_just_activated"] = f"{plan.capitalize()} plan activated in Test Mode (Payment ID: {pay_id})."
            st.rerun()
