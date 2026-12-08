"""Student Depression Predictor - single-file Streamlit app.
Run in VS Code terminal:  streamlit run app.py
Keep Student_Depression_Dataset.csv in the same folder as this file.
"""
import os
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Student_Depression_Dataset.csv")


def load_clean(path=DATA_PATH):
    df = pd.read_csv(path)
    df["Financial Stress"] = df["Financial Stress"].fillna(df["Financial Stress"].median())
    df = df.drop(["id", "Work Pressure", "Job Satisfaction"], axis=1)
    return df


def train(path=DATA_PATH):
    df = load_clean(path)
    x = pd.get_dummies(df.drop("Depression", axis=1))
    y = df["Depression"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_test_s = scaler.transform(x_test)

    model = RandomForestClassifier(
        n_estimators=500, max_depth=15, random_state=42, n_jobs=-1
    )
    model.fit(x_train_s, y_train)
    pred = model.predict(x_test_s)
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
    }
    options = {
        c: sorted(df[c].dropna().unique().tolist())
        for c in ["Gender", "City", "Profession", "Degree", "Sleep Duration",
                  "Dietary Habits"]
    }
    # The City column contains junk entries (e.g. "3.0", "M.Tech", "Rashi") that appear
    # only once or twice. Hide them from the dropdown; real cities have 50+ rows.
    city_counts = df["City"].value_counts()
    options["City"] = sorted(city_counts[city_counts >= 10].index.tolist())
    test_raw = df.loc[x_test.index]
    return model, scaler, list(x.columns), metrics, options, test_raw


def compare_models(path=DATA_PATH):
    """Train every model on the same split as the notebook and score them."""
    import time
    from sklearn.metrics import confusion_matrix, f1_score
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier

    df = load_clean(path)
    x = pd.get_dummies(df.drop("Depression", axis=1))
    y = df["Depression"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_test_s = scaler.transform(x_test)

    models = {
        "KNN (k=9)": KNeighborsClassifier(n_neighbors=9),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(max_depth=20, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, max_depth=15, random_state=42, n_jobs=-1
        ),
    }
    rows, cms = [], {}
    for name, m in models.items():
        t = time.time()
        m.fit(x_train_s, y_train)
        pred = m.predict(x_test_s)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1-score": f1_score(y_test, pred),
            "Time (s)": round(time.time() - t, 1),
        })
        cms[name] = confusion_matrix(y_test, pred)
    results = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    return results.reset_index(drop=True), cms


def predict(model, scaler, columns, inputs: dict):
    """inputs: raw (pre-dummy) feature values keyed by original column name."""
    row = pd.get_dummies(pd.DataFrame([inputs]))
    row = row.reindex(columns=columns, fill_value=0)
    scaled = scaler.transform(row)
    proba = model.predict_proba(scaled)[0, 1]
    return int(proba >= 0.5), float(proba)


st.set_page_config(page_title="Student Depression Predictor", page_icon="🧠", layout="wide")


@st.cache_resource(show_spinner="Training the Random Forest model (first run only)...")
def get_model():
    return train()


@st.cache_data
def get_data():
    return load_clean()


model, scaler, columns, metrics, options, test_raw = get_model()
df = get_data()

st.title("🧠 Student Depression Predictor")
st.caption("Random Forest model (500 trees, max depth 15) trained on the Student Depression Dataset.")

tab_predict, tab_presets, tab_compare, tab_explore, tab_model = st.tabs(
    ["🔮 Predict", "🧪 Test with presets", "🏆 Compare models", "📊 Explore data", "⚙️ Model info"]
)

# ---------------- Predict ----------------
with tab_predict:
    with st.form("input_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Personal")
            gender = st.selectbox("Gender", options["Gender"])
            age = st.number_input("Age", 15, 70, 21)
            city = st.selectbox("City", options["City"])
            profession = st.selectbox(
                "Profession", options["Profession"],
                index=options["Profession"].index("Student"),
            )
            degree = st.selectbox("Degree", options["Degree"])
        with c2:
            st.subheader("Academics & work")
            cgpa = st.slider("CGPA", 0.0, 10.0, 7.5, 0.01)
            academic_pressure = st.slider("Academic Pressure (0-5)", 0.0, 5.0, 3.0, 1.0)
            study_satisfaction = st.slider("Study Satisfaction (0-5)", 0.0, 5.0, 3.0, 1.0)
            hours = st.slider("Work/Study Hours per day", 0.0, 12.0, 6.0, 1.0)
            financial_stress = st.slider("Financial Stress (1-5)", 1.0, 5.0, 3.0, 1.0)
        with c3:
            st.subheader("Lifestyle & history")
            sleep = st.selectbox("Sleep Duration", options["Sleep Duration"])
            diet = st.selectbox("Dietary Habits", options["Dietary Habits"])
            suicidal = st.radio("Ever had suicidal thoughts?", ["No", "Yes"], horizontal=True)
            family = st.radio("Family history of mental illness?", ["No", "Yes"], horizontal=True)
        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

    if submitted:
        inputs = {
            "Gender": gender,
            "Age": float(age),
            "City": city,
            "Profession": profession,
            "Academic Pressure": academic_pressure,
            "CGPA": cgpa,
            "Study Satisfaction": study_satisfaction,
            "Sleep Duration": sleep,
            "Dietary Habits": diet,
            "Degree": degree,
            "Have you ever had suicidal thoughts ?": suicidal,
            "Work/Study Hours": hours,
            "Financial Stress": financial_stress,
            "Family History of Mental Illness": family,
        }
        label, prob = predict(model, scaler, columns, inputs)

        st.divider()
        left, right = st.columns([1, 2])
        left.metric("Depression probability", f"{prob:.1%}")
        right.progress(prob)
        if label == 1:
            st.error("The model predicts a **high likelihood of depression**.")
        else:
            st.success("The model predicts a **low likelihood of depression**.")
        st.info(
            "This is a statistical prediction from a student survey dataset, not a "
            "diagnosis. If you or someone you know is struggling, please talk to a "
            "mental health professional or someone you trust."
        )

# ---------------- Preset test samples ----------------
FEATURES = [c for c in df.columns if c != "Depression"]


@st.cache_data
def get_presets():
    """5 fixed real records from the hold-out test set (never seen in training)."""
    pos = test_raw[test_raw["Depression"] == 1].sample(3, random_state=7)
    neg = test_raw[test_raw["Depression"] == 0].sample(2, random_state=7)
    return pd.concat([pos, neg]).sample(frac=1, random_state=1).reset_index(drop=True)


def run_sample(row):
    label, prob = predict(model, scaler, columns, row[FEATURES].to_dict())
    return label, prob


with tab_presets:
    st.write(
        "These are **real records from the test set** (20% of the data the model never "
        "trained on), each with its true answer, so you can see if the model gets it right."
    )
    presets = get_presets()

    # --- one preset at a time ---
    idx = st.selectbox(
        "Choose a preset",
        range(len(presets)),
        format_func=lambda i: f"Preset {i + 1}",
    )
    row = presets.iloc[idx]
    st.dataframe(row[FEATURES].astype(str).rename("Value").to_frame(), use_container_width=True)
    if st.button("Run model on this preset", type="primary"):
        label, prob = run_sample(row)
        actual = int(row["Depression"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted", "Depressed" if label else "Not depressed")
        c2.metric("Actual", "Depressed" if actual else "Not depressed")
        c3.metric("Probability", f"{prob:.1%}")
        if label == actual:
            st.success("✅ Correct prediction")
        else:
            st.error("❌ Wrong prediction")

    # --- all presets together ---
    st.divider()
    st.subheader("Run all 5 presets")
    if st.button("Run all presets"):
        out = []
        for i, r in presets.iterrows():
            label, prob = run_sample(r)
            actual = int(r["Depression"])
            out.append({
                "Preset": i + 1,
                "Actual": "Depressed" if actual else "Not depressed",
                "Predicted": "Depressed" if label else "Not depressed",
                "Probability": f"{prob:.1%}",
                "Correct": "✅" if label == actual else "❌",
            })
        res = pd.DataFrame(out)
        st.dataframe(res, use_container_width=True, hide_index=True)
        st.metric("Score", f"{(res['Correct'] == '✅').sum()} / {len(res)} correct")

# ---------------- Compare models ----------------
@st.cache_resource(show_spinner=False)
def get_comparison():
    return compare_models()


with tab_compare:
    st.write(
        "Compares KNN, Naive Bayes, Decision Tree and Random Forest, "
        "all trained on the same 80% of the data and tested on the same 20%."
    )
    if st.button("Run model comparison", type="primary"):
        with st.spinner("Training all models (KNN can take a little while)..."):
            st.session_state["comparison"] = get_comparison()

    if "comparison" in st.session_state:
        results, cms = st.session_state["comparison"]
        best = results.iloc[0]
        st.success(f"Best model by accuracy: **{best['Model']}** ({best['Accuracy']:.2%})")

        st.dataframe(
            results.style.format(
                {"Accuracy": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}", "F1-score": "{:.2%}"}
            ),
            use_container_width=True, hide_index=True,
        )

        st.subheader("Metric comparison")
        st.bar_chart(results.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score"]])

        st.subheader("Confusion matrices")
        cols = st.columns(3)
        for i, (name, cm) in enumerate(cms.items()):
            with cols[i % 3]:
                st.write(f"**{name}**")
                st.dataframe(
                    pd.DataFrame(
                        cm,
                        index=["Actual: No", "Actual: Yes"],
                        columns=["Pred: No", "Pred: Yes"],
                    )
                )

# ---------------- Explore ----------------
with tab_explore:
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(df):,}")
    b.metric("Columns", df.shape[1])
    c.metric("Depression rate", f"{df['Depression'].mean():.1%}")

    st.subheader("Depression by feature")
    feat = st.selectbox(
        "Choose a feature",
        ["Academic Pressure", "Financial Stress", "Study Satisfaction", "Sleep Duration",
         "Dietary Habits", "Gender", "Have you ever had suicidal thoughts ?",
         "Family History of Mental Illness"],
    )
    rate = df.groupby(feat)["Depression"].mean().mul(100).rename("Depression rate (%)")
    st.bar_chart(rate)

    st.subheader("Age distribution")
    st.bar_chart(df["Age"].value_counts().sort_index())

    with st.expander("Show raw data"):
        st.dataframe(df, use_container_width=True)

# ---------------- Model info ----------------
with tab_model:
    st.subheader("Random Forest Classifier(20% split, stratified)")
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    m2.metric("Precision", f"{metrics['precision']:.2%}")
    m3.metric("Recall", f"{metrics['recall']:.2%}")

    st.subheader("Top 15 most important features")
    imp = (
        pd.Series(model.feature_importances_, index=columns)
        .sort_values(ascending=False).head(15)
    )
    st.bar_chart(imp)
    st.caption(
        "Pipeline: fill Financial Stress NaNs with the median → drop id, Work Pressure, "
        "Job Satisfaction → one-hot encode → StandardScaler → RandomForestClassifier."
    )