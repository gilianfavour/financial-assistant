
import streamlit as st
import joblib, json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from transformers import pipeline

st.set_page_config(
    page_title="AI Financial Assistant",
    page_icon="💰",
    layout="wide"
)

FINANCE_CONTEXT = """
Financial management requires careful budgeting and saving.
The 50/30/20 rule suggests spending 50% on needs, 30% on wants, and saving 20%.
An emergency fund should cover 3 to 6 months of living expenses.
To save money, automate your savings, track your expenses, and avoid impulse buying.
To start saving, open a separate savings account and set up automatic transfers every payday.
Fraud signs include unusual transaction amounts, unknown recipients, and late night transfers.
Mobile money fraud typically involves TRANSFER and CASH_OUT transactions that drain accounts completely.
To avoid fraud, never share your PIN, verify recipients before sending money, and monitor your account regularly.
Money laundering signs include cross currency transfers, self transfers, and suspiciously round amounts.
To reduce debt, pay off high interest debt first using the avalanche method.
To improve your credit score, pay bills on time and keep credit utilization below 30%.
Budgeting tips include tracking all income and expenses monthly and setting spending limits per category.
Investing early allows compound interest to grow your wealth significantly over time.
Diversifying investments reduces risk by spreading money across different asset types.
Small businesses should separate personal and business finances and track all transactions.
To detect a fraudulent transaction, look for transfers to unknown accounts, full account drains, and mismatched amounts.
The best way to budget is to list all income sources, subtract fixed expenses, then allocate remaining money to savings and wants.
Mobile money safety tips include checking recipient details twice, using transaction PINs, and enabling SMS alerts.
Signs of overspending include running out of money before month end, no savings, and increasing debt.
To improve financial health, reduce unnecessary subscriptions, cook at home, and track every expense.
Financial goals should be specific, measurable, achievable, relevant and time bound using the SMART framework.
"""

@st.cache_resource
def load_models():
    m = {
        "aml":      joblib.load("model_aml.pkl"),
        "paysim":   joblib.load("model_paysim.pkl"),
        "spending": joblib.load("model_spending.pkl"),
        "sc_aml":   joblib.load("scaler_aml.pkl"),
        "sc_pay":   joblib.load("scaler_paysim.pkl"),
        "sc_spend": joblib.load("scaler_spending.pkl"),
    }
    return m

@st.cache_resource
def load_chatbot():
    return pipeline(
        "question-answering",
        model="distilbert-base-cased-distilled-squad"
    )

models  = load_models()
chatbot = load_chatbot()

# ── Sidebar ───────────────────────────────────────────────────
st.sidebar.title("💰 AI Financial Assistant")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "🏠 Dashboard",
    "🔍 Fraud Checker",
    "📈 Spending Predictor",
    "⚠️ Risk Scorer",
    "💬 Financial Chatbot"
])
st.sidebar.markdown("---")
st.sidebar.info("Built with XGBoost + DistilBERT | IBM AML + PaySim datasets")

# ============================================================
# PAGE 1 — DASHBOARD
# ============================================================
if page == "🏠 Dashboard":
    st.title("💰 AI Financial Assistant")
    st.markdown("### Intelligent financial analysis powered by machine learning")
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AML Fraud Recall",      "64%",   "XGBoost")
    c2.metric("Mobile Fraud Recall",   "100%",  "XGBoost")
    c3.metric("Spending Model R²",     "0.66",  "Regressor")
    c4.metric("Transactions Analyzed", "11.4M", "2 Datasets")

    st.markdown("---")
    st.markdown("### Platform Features")
    st.markdown("""
    | Page | What it does |
    |------|-------------|
    | 🔍 Fraud Checker | Detect suspicious mobile money or bank transactions using ML |
    | 📈 Spending Predictor | Predict your next transaction amount from your history |
    | ⚠️ Risk Scorer | Get your personal financial risk profile and recommendations |
    | 💬 Financial Chatbot | Ask financial questions and get intelligent answers |
    """)

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Transaction Types (PaySim)")
        df = pd.DataFrame({
            "Type":  ["CASH_OUT","PAYMENT","CASH_IN","TRANSFER","DEBIT"],
            "Count": [2237500, 2151495, 1399284, 532909, 41432],
            "Fraud": [True, False, False, True, False]
        })
        fig = px.bar(df, x="Type", y="Count",
                     color="Fraud",
                     color_discrete_map={True:"crimson",False:"steelblue"},
                     title="Fraud only in TRANSFER & CASH_OUT")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Fraud Rate Comparison")
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            name="IBM AML",
            x=["Legitimate","Fraud"],
            y=[5073168, 5177],
            marker_color=["steelblue","crimson"]
        ))
        fig2.add_trace(go.Bar(
            name="PaySim",
            x=["Legitimate","Fraud"],
            y=[6354407, 8213],
            marker_color=["royalblue","darkred"]
        ))
        fig2.update_layout(barmode="group", title="Fraud Distribution")
        st.plotly_chart(fig2, use_container_width=True)

# ============================================================
# PAGE 2 — FRAUD CHECKER
# ============================================================
elif page == "🔍 Fraud Checker":
    st.title("🔍 Fraud Transaction Checker")
    tab1, tab2 = st.tabs(["📱 Mobile Money (PaySim)", "🏦 Bank Transfer (AML)"])

    with tab1:
        st.subheader("Mobile Money Fraud Detection")
        c1, c2 = st.columns(2)
        with c1:
            tx_type  = st.selectbox("Transaction Type", ["TRANSFER","CASH_OUT"])
            amount   = st.number_input("Amount", min_value=0.0, value=50000.0)
            old_bal  = st.number_input("Your Balance Before", min_value=0.0, value=100000.0)
            new_bal  = st.number_input("Your Balance After",  min_value=0.0, value=50000.0)
        with c2:
            old_dest = st.number_input("Recipient Balance Before", min_value=0.0, value=0.0)
            new_dest = st.number_input("Recipient Balance After",  min_value=0.0, value=50000.0)
            st.info("💡 Tip: Fraud often drains your account to zero completely.")

        if st.button("🔍 Check Transaction", key="pay"):
            type_enc       = 4 if tx_type=="TRANSFER" else 1
            orig_diff      = old_bal - new_bal
            dest_diff      = new_dest - old_dest
            orig_drained   = int(new_bal == 0)
            full_drain     = int(amount == old_bal)
            log_amt        = np.log1p(amount)
            dest_was_empty = int(old_dest == 0)
            bal_mismatch   = abs(amount - orig_diff)

            feat   = np.array([[type_enc, log_amt, old_bal, new_bal,
                                 old_dest, new_dest, orig_diff, dest_diff,
                                 orig_drained, full_drain, dest_was_empty, bal_mismatch]])
            scaled = models["sc_pay"].transform(feat)
            prob   = models["paysim"].predict_proba(scaled)[0][1]
            pred   = models["paysim"].predict(scaled)[0]

            st.markdown("---")
            if pred == 1:
                st.error(f"🚨 FRAUD DETECTED — Probability: {prob*100:.1f}%")
                st.markdown("**Action:** Block this transaction and contact your mobile money provider immediately.")
            else:
                st.success(f"✅ Transaction Looks Legitimate — Fraud Probability: {prob*100:.1f}%")

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(prob*100, 1),
                title={"text":"Fraud Probability (%)"},
                gauge={"axis":{"range":[0,100]},
                       "bar": {"color":"crimson" if prob>0.5 else "steelblue"},
                       "steps":[{"range":[0,30],  "color":"lightgreen"},
                                {"range":[30,70], "color":"lightyellow"},
                                {"range":[70,100],"color":"lightsalmon"}]}
            ))
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Bank Transfer (AML) Detection")
        c1, c2 = st.columns(2)
        with c1:
            hour       = st.slider("Transaction Hour", 0, 23, 12)
            day        = st.slider("Day of Month", 1, 31, 15)
            dow        = st.slider("Day of Week (0=Mon)", 0, 6, 2)
            cross_curr = st.checkbox("Cross-Currency Transaction")
            self_tx    = st.checkbox("Sending to Own Account")
        with c2:
            amt_paid   = st.number_input("Amount Paid",     min_value=0.0, value=5000.0)
            amt_recv   = st.number_input("Amount Received", min_value=0.0, value=5000.0)
            pay_fmt    = st.selectbox("Payment Format",
                         ["Cheque","ACH","Wire","Reinvestment","Credit Card","Bitcoin"])
            acct_count = st.number_input("Your Total Transactions", min_value=1, value=10)
            uniq_banks = st.number_input("Unique Banks Sent To", min_value=1, value=2)

        fmt_map = {"Cheque":0,"ACH":1,"Wire":2,"Reinvestment":3,"Credit Card":4,"Bitcoin":5}

        if st.button("🔍 Check for Laundering", key="aml"):
            amt_diff = amt_paid - amt_recv
            feat     = np.array([[hour, day, dow,
                                   int(cross_curr), amt_diff,
                                   np.log1p(amt_paid), np.log1p(amt_recv),
                                   int(self_tx), fmt_map[pay_fmt],
                                   acct_count, amt_paid, uniq_banks, uniq_banks, 0.0]])
            scaled   = models["sc_aml"].transform(feat)
            prob     = models["aml"].predict_proba(scaled)[0][1]
            pred     = models["aml"].predict(scaled)[0]

            st.markdown("---")
            if pred == 1:
                st.error(f"🚨 SUSPICIOUS — Laundering Probability: {prob*100:.1f}%")
                st.markdown("**Action:** Report to your bank compliance department immediately.")
            else:
                st.success(f"✅ Looks Clean — Laundering Probability: {prob*100:.1f}%")

            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(prob*100, 1),
                title={"text":"Laundering Probability (%)"},
                gauge={"axis":{"range":[0,100]},
                       "bar": {"color":"crimson" if prob>0.5 else "steelblue"},
                       "steps":[{"range":[0,30],  "color":"lightgreen"},
                                {"range":[30,70], "color":"lightyellow"},
                                {"range":[70,100],"color":"lightsalmon"}]}
            ))
            st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE 3 — SPENDING PREDICTOR
# ============================================================
elif page == "📈 Spending Predictor":
    st.title("📈 Spending Predictor")
    st.markdown("Predict your next transaction amount based on your transaction history.")

    c1, c2 = st.columns(2)
    with c1:
        tx_type   = st.selectbox("Transaction Type",
                    ["TRANSFER","CASH_OUT","PAYMENT","CASH_IN","DEBIT"])
        step      = st.slider("Time Step", 1, 743, 200)
        prev_amt  = st.number_input("Last Transaction Amount",     min_value=0.0, value=50000.0)
        prev_bal  = st.number_input("Balance at Last Transaction", min_value=0.0, value=100000.0)
    with c2:
        rolling3   = st.number_input("Avg of Last 3 Transactions", min_value=0.0, value=45000.0)
        old_bal    = st.number_input("Current Balance",            min_value=0.0, value=80000.0)
        orig_drain = st.checkbox("Was last account fully drained?")
        dest_empty = st.checkbox("Was recipient account empty?")

    type_map = {"TRANSFER":4,"CASH_OUT":1,"PAYMENT":3,"CASH_IN":0,"DEBIT":2}

    if st.button("📈 Predict Next Spending"):
        feat      = np.array([[type_map[tx_type], step,
                                prev_amt, prev_bal, rolling3,
                                np.log1p(prev_amt), old_bal,
                                int(orig_drain), int(dest_empty)]])
        scaled    = models["sc_spend"].transform(feat)
        predicted = models["spending"].predict(scaled)[0]
        diff      = predicted - prev_amt

        st.markdown("---")
        st.success(f"💡 Predicted Next Transaction: **{predicted:,.2f}**")

        if diff > 0:
            st.warning(f"📈 {diff:,.2f} MORE than your last transaction — is this planned?")
        else:
            st.info(f"📉 {abs(diff):,.2f} LESS than your last transaction — spending stable.")

        fig = go.Figure(go.Indicator(
            mode="number+delta",
            value=round(predicted, 2),
            delta={"reference": prev_amt, "valueformat":".2f"},
            title={"text":"Predicted vs Last Transaction"}
        ))
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE 4 — RISK SCORER
# ============================================================
elif page == "⚠️ Risk Scorer":
    st.title("⚠️ Financial Risk Scorer")
    st.markdown("Get your personal financial risk profile based on your behaviour.")

    c1, c2 = st.columns(2)
    with c1:
        cash_out_pct = st.slider("% of transactions that are Cash Outs", 0, 100, 20)
        avg_amount   = st.number_input("Average Transaction Amount", min_value=0.0, value=50000.0)
        has_cross    = st.checkbox("Do you make cross-currency transactions?")
    with c2:
        unique_recip = st.number_input("Unique Recipients per Month", min_value=1, value=5)
        max_amount   = st.number_input("Largest Single Transaction",  min_value=0.0, value=200000.0)

    if st.button("⚠️ Calculate Risk Score"):
        score = 0
        flags = []
        tips  = []

        if cash_out_pct > 70:
            score += 1
            flags.append("🔴 High cash-out ratio (>70%)")
            tips.append("Reduce cash withdrawals and keep funds in traceable accounts.")
        if unique_recip > 10:
            score += 1
            flags.append("🔴 Sending to too many unique recipients")
            tips.append("Limit transfers to known and verified recipients only.")
        if avg_amount > 500000:
            score += 1
            flags.append("🔴 Very high average transaction amount")
            tips.append("Ensure large transactions are fully documented and justified.")
        if has_cross:
            flags.append("🟡 Cross-currency transactions — monitor closely")
            tips.append("Cross-currency transfers are a known money laundering signal.")

        st.markdown("---")
        labels = {0:"✅ Low Risk", 1:"⚠️ Moderate Risk",
                  2:"⚠️ High Risk", 3:"🚨 Very High Risk"}
        colors = {0:"success", 1:"warning", 2:"warning", 3:"error"}
        getattr(st, colors[score])(f"{labels[score]} (Score: {score}/3)")

        for flag in flags:
            st.markdown(flag)

        if tips:
            st.markdown("### 💡 Recommendations")
            for tip in tips:
                st.markdown(f"- {tip}")

        fig = go.Figure(go.Scatterpolar(
            r=[min(cash_out_pct/100,1), min(unique_recip/20,1),
               min(avg_amount/1_000_000,1), int(has_cross)*0.8,
               min(cash_out_pct/100,1)],
            theta=["Cash Out Ratio","Unique Recipients",
                   "Avg Amount","Cross Currency","Cash Out Ratio"],
            fill="toself",
            line_color="crimson" if score>=2 else "steelblue"
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0,1])),
            title="Your Risk Radar"
        )
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE 5 — CHATBOT
# ============================================================
elif page == "💬 Financial Chatbot":
    st.title("💬 AI Financial Chatbot")
    st.markdown("Ask me anything about budgeting, saving, fraud, or financial management.")

    # Quick question buttons
    st.markdown("**Quick questions:**")
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("💰 How to save?"):
        st.session_state["auto_q"] = "How do I start saving money?"
    if c2.button("🚨 Spot fraud?"):
        st.session_state["auto_q"] = "How do I detect a fraudulent transaction?"
    if c3.button("📊 50/30/20 rule?"):
        st.session_state["auto_q"] = "What is the 50/30/20 budgeting rule?"
    if c4.button("📉 Reduce debt?"):
        st.session_state["auto_q"] = "How do I reduce my debt?"

    st.markdown("---")

    if "messages" not in st.session_state:
        st.session_state.messages = [{
            "role": "assistant",
            "content": (
                "👋 Hello! I am your AI Financial Assistant. "
                "I can help with budgeting, saving, fraud detection, "
                "and financial advice. What would you like to know?"
            )
        }]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    auto_q = st.session_state.pop("auto_q", "")
    prompt = st.chat_input("Ask about your finances...") or auto_q

    if prompt:
        st.session_state.messages.append({"role":"user","content":prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = chatbot(question=prompt, context=FINANCE_CONTEXT)
                    answer = result["answer"].strip()
                    conf   = result["score"]

                    if conf < 0.05 or len(answer) < 10:
                        answer = (
                            "Great question! Here are some key financial principles: "
                            "Follow the 50/30/20 rule for budgeting, build a 3-6 month "
                            "emergency fund, automate your savings, avoid impulse spending, "
                            "and always verify transactions to protect yourself from fraud."
                        )
                    st.markdown(answer)
                    st.session_state.messages.append({"role":"assistant","content":answer})
                except Exception as e:
                    st.error(f"Error: {e}")
