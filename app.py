import json

import joblib
import streamlit as st

import train
from src.model import METRICS_PATH, MODEL_PATH, age_to_group, predict_risk, risk_band

st.set_page_config(page_title="Diabetes Risk Check", page_icon="🩺", layout="centered")

st.markdown("""
<style>
.card{border-radius:14px;padding:1.5rem 1.8rem;margin:1.2rem 0 .6rem 0;border-left:10px solid}
.card .label{font-size:.95rem;opacity:.8}
.card .big{font-size:2.4rem;font-weight:700;line-height:1.15}
.lower{background:#eaf7ee;border-color:#2e9e57}
.moderate{background:#fff6e0;border-color:#e0a100}
.higher{background:#fdeaea;border-color:#d63b3b}
.note{color:#667;font-size:.88rem}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        with st.spinner("Getting things ready for the first time..."):
            train.main()
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_stats():
    return json.loads(METRICS_PATH.read_text())


YES_NO = ["No", "Yes"]
HEALTH = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}

model = get_model()
stats = get_stats()

st.title("🩺 Diabetes Risk Check")
st.write("Answer a few simple questions about yourself. You will see an estimate of your "
         "chance of having diabetes, based on health surveys of over 240,000 adults. "
         "Works for women and men.")

with st.form("risk_form"):
    st.subheader("1. About you")
    c1, c2 = st.columns(2)
    sex = c1.radio("Sex", ["Female", "Male"], horizontal=True)
    age = c2.number_input("Age (years)", 18, 99, 45)

    st.subheader("2. Your body")
    units = st.radio("Units", ["Metric (cm, kg)", "US (ft/in, lb)"], horizontal=True)
    c3, c4 = st.columns(2)
    if units.startswith("Metric"):
        height_m = c3.number_input("Height (cm)", 120, 220, 170) / 100
        weight_kg = c4.number_input("Weight (kg)", 30, 250, 75)
    else:
        feet = c3.number_input("Height (ft)", 4, 7, 5)
        inches = c3.number_input("Height (in)", 0, 11, 7)
        height_m = (feet * 12 + inches) * 0.0254
        weight_kg = c4.number_input("Weight (lb)", 70, 550, 165) * 0.45359
    bmi = weight_kg / height_m ** 2
    st.caption(f"Your BMI works out to **{bmi:.1f}**.")

    st.subheader("3. Your health")
    c5, c6 = st.columns(2)
    high_bp = c5.radio("Has a doctor told you that you have high blood pressure?", YES_NO,
                       horizontal=True)
    high_chol = c6.radio("Has a doctor told you that you have high cholesterol?", YES_NO,
                         horizontal=True)
    c7, c8 = st.columns(2)
    heart = c7.radio("Have you had heart disease or a heart attack?", YES_NO, horizontal=True)
    stroke = c8.radio("Have you ever had a stroke?", YES_NO, horizontal=True)
    walking = st.radio("Do you have serious difficulty walking or climbing stairs?", YES_NO,
                       horizontal=True)
    general = st.select_slider("How would you rate your health in general?",
                               options=list(HEALTH), value=3, format_func=HEALTH.get)

    st.subheader("4. Lifestyle")
    c9, c10 = st.columns(2)
    smoker = c9.radio("Have you smoked at least 100 cigarettes in your life?", YES_NO,
                      horizontal=True)
    active = c10.radio("Any physical activity in the past 30 days, other than your job?",
                       YES_NO, index=1, horizontal=True)

    submitted = st.form_submit_button("Check my risk", type="primary")

if submitted:
    if not 12 <= bmi <= 60:
        st.warning("That height and weight give an unusual BMI. Please check the values.")
    person = {"age_group": age_to_group(age), "sex": sex.lower(), "bmi": round(bmi),
              "high_bp": int(high_bp == "Yes"), "high_chol": int(high_chol == "Yes"),
              "smoker": int(smoker == "Yes"), "physically_active": int(active == "Yes"),
              "heart_disease": int(heart == "Yes"), "stroke": int(stroke == "Yes"),
              "general_health": general, "difficulty_walking": int(walking == "Yes")}
    prob = predict_risk(model, person)
    band = risk_band(prob)
    title, msg = {
        "lower": ("Lower risk", "Your answers look like those of people who rarely have diabetes."),
        "moderate": ("Moderate risk", "Your answers show some factors linked with diabetes."),
        "higher": ("Higher risk", "Your answers show several factors linked with diabetes."),
    }[band]
    st.markdown(f'<div class="card {band}"><div class="label">{title}</div>'
                f'<div class="big">{prob * 100:.0f}% estimated chance</div>{msg}</div>',
                unsafe_allow_html=True)
    st.progress(min(max(prob, 0.0), 1.0))

    same = stats["prevalence"].get(f"{sex.lower()}|{person['age_group']}")
    if same is not None:
        st.write(f"For comparison, about **{same * 100:.0f}%** of {sex.lower()}s in your "
                 "age group have diabetes.")

    tips = []
    if bmi >= 25:
        better = predict_risk(model, {**person, "bmi": 24})
        if prob - better >= 0.01:
            tips.append(f"Reaching a healthy weight (BMI under 25) could lower your estimate "
                        f"to about {better * 100:.0f}%.")
    if active == "No":
        better = predict_risk(model, {**person, "physically_active": 1})
        if prob - better >= 0.005:
            tips.append(f"Regular physical activity is linked with a lower estimate "
                        f"(about {better * 100:.0f}% for you).")
    if band != "lower":
        tips.append("A simple blood test (HbA1c or fasting glucose) can confirm where you stand. "
                    "Consider asking your doctor.")
    if tips:
        st.subheader("What you can do")
        for t in tips:
            st.write("• " + t)

    st.markdown('<p class="note">This is a screening estimate from survey data, not a diagnosis. '
                'It cannot replace a medical test. Please talk to a doctor about any health '
                'concerns.</p>', unsafe_allow_html=True)
