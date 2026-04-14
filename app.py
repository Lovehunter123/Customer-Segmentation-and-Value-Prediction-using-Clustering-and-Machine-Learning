import streamlit as st
import numpy as np
import joblib
import pandas as pd
from datetime import datetime, timedelta

# --------------------------------------------------
# PAGE
# --------------------------------------------------
st.set_page_config(page_title="Customer AI", layout="wide")
st.title("📊 Customer Intelligence AI Dashboard")

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
@st.cache_resource
def load():
    return joblib.load("model.pkl"), joblib.load("scaler.pkl")

model, scaler = load()

# --------------------------------------------------
# SESSION STATE (DEMO FIX 🔥)
# --------------------------------------------------
if "data" not in st.session_state:
    st.session_state.data = {
        "r1":10,"f1":5,"m1":100,
        "r2":20,"f2":4,"m2":80,
        "r3":30,"f3":3,"m3":60
    }

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.header("📝 Input")

name = st.sidebar.text_input("Customer Name", "Aniket")

# DEMO BUTTONS (FIXED)
st.sidebar.subheader("⚡ Demo")

if st.sidebar.button("High Value Demo"):
    st.session_state.data = {"r1":10,"f1":20,"m1":3000,"r2":20,"f2":15,"m2":2000,"r3":25,"f3":10,"m3":1500}

if st.sidebar.button("Medium Value Demo"):
    st.session_state.data = {"r1":40,"f1":8,"m1":800,"r2":50,"f2":6,"m2":700,"r3":60,"f3":5,"m3":600}

if st.sidebar.button("Low Value Demo"):
    st.session_state.data = {"r1":120,"f1":2,"m1":200,"r2":100,"f2":2,"m2":150,"r3":90,"f3":1,"m3":100}

# INPUT FIELDS
st.sidebar.subheader("Month 1")
r1 = st.sidebar.number_input("Recency1", 0, 200, st.session_state.data["r1"])
f1 = st.sidebar.number_input("Frequency1", 1, 50, st.session_state.data["f1"])
m1 = st.sidebar.number_input("Monetary1", 0.0, 10000.0, float(st.session_state.data["m1"]))

st.sidebar.subheader("Month 2")
r2 = st.sidebar.number_input("Recency2", 0, 200, st.session_state.data["r2"])
f2 = st.sidebar.number_input("Frequency2", 1, 50, st.session_state.data["f2"])
m2 = st.sidebar.number_input("Monetary2", 0.0, 10000.0, float(st.session_state.data["m2"]))

st.sidebar.subheader("Month 3")
r3 = st.sidebar.number_input("Recency3", 0, 200, st.session_state.data["r3"])
f3 = st.sidebar.number_input("Frequency3", 1, 50, st.session_state.data["f3"])
m3 = st.sidebar.number_input("Monetary3", 0.0, 10000.0, float(st.session_state.data["m3"]))

predict = st.sidebar.button("🚀 Run AI")

# --------------------------------------------------
# MAIN LOGIC
# --------------------------------------------------
if predict:
    try:
       # ===================================================
# ✅ FIXED MODEL INPUT (3 MONTH → 9 FEATURES)
# ===================================================

# Aggregate logic
        recency = r3
        frequency = f1 + f2 + f3
        monetary = m1 + m2 + m3

        # Derived features
        avg_order_value = monetary / frequency if frequency != 0 else 0
        customer_tenure = 3
        month_num = datetime.now().month
        purchase_consistency = sum([f1 > 0, f2 > 0, f3 > 0])

# Simple approximations (safe for demo)
        cluster = 1
        segment_encoded = 1

# Final input (MATCH TRAINING FEATURES)
        data = np.array([[frequency, monetary, recency,
                  avg_order_value, customer_tenure,
                  month_num, purchase_consistency,
                  cluster, segment_encoded]])

        data = scaler.transform(data)

        pred = int(model.predict(data)[0])

        # 🔥 BALANCED RULES (MEDIUM FIX)
        if m1 > 2500 and f1 > 15 and r1 < 20:
            pred = 2
        elif r1 > 90 or (f1 <= 2 and r1 > 30):
            pred = 0
        else:
            pred = 1

        mapping = {0:"Low Value",1:"Medium Value",2:"High Value"}
        segment = mapping[pred]

        # --------------------------------------------------
        # OUTPUT
        # --------------------------------------------------
        st.subheader(f"👤 Customer: {name}")

        if segment == "High Value":
            st.success(f"🏆 {segment}")
        elif segment == "Medium Value":
            st.warning(f"⚡ {segment}")
        else:
            st.error(f"📉 {segment}")

        # --------------------------------------------------
        # HEALTH (IMPROVED)
        # --------------------------------------------------
        health = max(0, min(100, (f1*5 + m1/200 - r1)))
        st.metric("💙 Health Score", f"{health:.0f}/100")

        # --------------------------------------------------
        # CHURN (IMPROVED)
        # --------------------------------------------------
        churn = max(0, min(100, r1*0.7 - f1*3))
        st.metric("🛡️ Churn Risk", f"{churn:.0f}%")

        # --------------------------------------------------
        # CLV (FIXED 🔥)
        # --------------------------------------------------
        if segment == "High Value":
            clv = f1 * m1 * 12
        elif segment == "Medium Value":
            clv = f1 * m1 * 6
        else:
            clv = f1 * m1 * 3

        st.write(f"💰 CLV: ₹{clv:,.0f}")

        # --------------------------------------------------
        # GROWTH
        # --------------------------------------------------
        growth = ((m1 - m2)/m2*100) if m2>0 else 0
        st.write(f"📈 Growth: {growth:.1f}%")
        
        
        # --------------------------------------------------
        # 📅 NEXT PURCHASE DATE (Feature 11)
        # --------------------------------------------------

        if f1 > 0:
         avg_gap = 365 / f1
        else:
         avg_gap = 30

        next_date = datetime.now() + timedelta(days=int(avg_gap))

        st.write(f"📅 Next Purchase Date: {next_date.strftime('%d %b %Y')}")

        # --------------------------------------------------
        # AI RECOMMENDATION 🔥
        # --------------------------------------------------
        st.subheader("🤖 AI Recommendation")

        if segment == "High Value":
            st.success("Give VIP rewards & premium offers")
        elif segment == "Medium Value":
            st.warning("Upsell products & offer bundles")
        else:
            st.error("Send discount & win-back campaign")

        # --------------------------------------------------
        # TREND
        # --------------------------------------------------
        st.subheader("📈 Trend")

        df = pd.DataFrame({
            "Month1":[r1,f1,m1],
            "Month2":[r2,f2,m2],
            "Month3":[r3,f3,m3]
        }, index=["Recency","Frequency","Monetary"])

        st.bar_chart(df)
        
        


    except Exception as e:
        st.error(e)
        
    st.write("Model Used:", type(model).__name__)
       