
from pathlib import Path
import io

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# CUSTOM CSS DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1150px;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

p, label {
    color: #cbd5e1;
}

.hero {
    background: linear-gradient(
        120deg,
        #172554,
        #312e81,
        #4c1d95
    );
    padding: 35px;
    border-radius: 18px;
    border: 1px solid #4338ca;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 42px;
    margin-bottom: 8px;
    color: white !important;
}

.hero p {
    font-size: 17px;
    color: #dbeafe;
    margin-bottom: 0;
}

.metric-card {
    background: #172033;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #334155;
    text-align: center;
    min-height: 115px;
}

.metric-label {
    color: #94a3b8;
    font-size: 14px;
    margin-bottom: 8px;
}

.metric-value {
    color: #60a5fa;
    font-size: 30px;
    font-weight: bold;
}

.section-card {
    background: #172033;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 24px;
    margin-top: 12px;
    margin-bottom: 18px;
}

.result-card {
    background: linear-gradient(
        120deg,
        #172554,
        #312e81
    );
    border: 1px solid #6366f1;
    padding: 25px;
    border-radius: 16px;
    margin-top: 20px;
    text-align: center;
}

.result-category {
    font-size: 30px;
    font-weight: bold;
    color: #ffffff;
    margin-top: 10px;
}

.example-card {
    background: #172033;
    border: 1px solid #334155;
    border-left: 4px solid #818cf8;
    border-radius: 10px;
    padding: 15px;
    margin-bottom: 12px;
    color: #e2e8f0;
}

div.stButton > button {
    background: linear-gradient(
        90deg,
        #4f46e5,
        #7c3aed
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 20px;
    font-weight: bold;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #6366f1,
        #8b5cf6
    );
    color: white;
    border: none;
}

textarea {
    background-color: #172033 !important;
    color: white !important;
    border-radius: 12px !important;
}

[data-testid="stMetric"] {
    background: #172033;
    border: 1px solid #334155;
    padding: 15px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #60a5fa;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

hr {
    border-color: #334155;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    padding-top: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🤖 HelpDesk AI</h1>
    <p>
        Intelligent Support Ticket Classification
        <br>
        Automatically organize customer support requests
        using machine learning.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATASET
# ==========================================

DATA_PATH = Path(__file__).resolve().parent / "tickets.csv"

if not DATA_PATH.exists():
    st.error(
        "⚠️ tickets.csv was not found. "
        "Place it in the same folder as app.py."
    )
    st.stop()

try:
    csv_contents = DATA_PATH.read_bytes()
    tickets = pd.read_csv(io.BytesIO(csv_contents))

except Exception:
    st.error(
        "Unable to read tickets.csv. "
        "Please check that the file is a valid CSV."
    )
    st.stop()


# ==========================================
# VALIDATE DATASET
# ==========================================

required_columns = {"request", "category"}

if not required_columns.issubset(tickets.columns):
    st.error(
        "Invalid dataset. Required columns: "
        "request and category."
    )
    st.stop()

tickets = tickets[["request", "category"]].copy()

if tickets.isna().any().any():
    st.error(
        "Invalid dataset. Missing values were found."
    )
    st.stop()

tickets["request"] = tickets["request"].astype(str)
tickets["category"] = tickets["category"].astype(str)

if (
    (tickets["request"].str.strip() == "").any()
    or (tickets["category"].str.strip() == "").any()
):
    st.error(
        "Invalid dataset. Blank requests or categories "
        "were found."
    )
    st.stop()

expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

actual_counts = tickets["category"].value_counts().to_dict()

if len(tickets) != 90 or actual_counts != expected_counts:
    st.error(
        "Invalid dataset. Expected exactly 90 requests: "
        "30 Technology, 30 Billing, and 30 Account Access."
    )
    st.stop()


# ==========================================
# MODEL TRAINING AND EVALUATION
# ==========================================

@st.cache_data
def train_model(csv_data):

    data = pd.read_csv(io.BytesIO(csv_data))

    X = data["request"]
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return model, accuracy, len(X_test)


model, accuracy, test_examples = train_model(csv_contents)


# ==========================================
# DASHBOARD METRICS
# ==========================================

st.markdown("## 📊 Dashboard Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Total Requests</div>
            <div class="metric-value">90</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Test Accuracy</div>
            <div class="metric-value">{accuracy:.1%}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Test Examples</div>
            <div class="metric-value">{test_examples}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# CATEGORY BREAKDOWN
# ==========================================

st.markdown("## 📁 Ticket Categories")

category_col1, category_col2, category_col3 = st.columns(3)

with category_col1:
    st.markdown(
        """
        <div class="section-card">
            <h3>💻 Technology</h3>
            <h2 style="color:#60a5fa !important;">30</h2>
            <p>Computer problems, crashes, and slow devices.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with category_col2:
    st.markdown(
        """
        <div class="section-card">
            <h3>💳 Billing</h3>
            <h2 style="color:#34d399 !important;">30</h2>
            <p>Charges, invoices, and refund requests.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with category_col3:
    st.markdown(
        """
        <div class="section-card">
            <h3>🔐 Account Access</h3>
            <h2 style="color:#c084fc !important;">30</h2>
            <p>Passwords, sign-in, and account recovery.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

st.caption(
    "Accuracy measures performance on fictional test data, "
    "not confidence in an individual prediction."
)

st.divider()


# ==========================================
# CLASSIFICATION SECTION
# ==========================================

st.markdown("## 🔍 Classify a Support Request")

st.markdown(
    """
    <p>
    Enter a customer support message below.
    HelpDesk AI will analyze the text and predict
    the most appropriate category.
    </p>
    """,
    unsafe_allow_html=True
)

request_text = st.text_area(
    "Customer Support Request",
    height=180,
    placeholder=(
        "Example: My laptop keeps freezing "
        "whenever I open applications..."
    ),
    label_visibility="visible"
)

classify = st.button(
    "🚀 Classify Request",
    use_container_width=True
)

if classify:

    if not request_text.strip():

        st.warning(
            "Please enter a support request before classifying."
        )

    else:

        prediction = model.predict(
            [request_text.strip()]
        )[0]

        category_icons = {
            "Technology": "💻",
            "Billing": "💳",
            "Account Access": "🔐"
        }

        icon = category_icons.get(prediction, "📌")

        st.markdown(
            f"""
            <div class="result-card">
                <p style="color:#c7d2fe;">
                    PREDICTED SUPPORT CATEGORY
                </p>
                <div class="result-category">
                    {icon} {prediction}
                </div>
                <p style="color:#c7d2fe;">
                    Your request has been classified.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# EXAMPLE REQUESTS
# ==========================================

st.divider()

st.markdown("## 💡 Example Requests")

examples = [
    (
        "💻 Technology",
        "My computer keeps freezing when I open programs."
    ),
    (
        "💳 Billing",
        "I was charged twice for my monthly subscription."
    ),
    (
        "🔐 Account Access",
        "I forgot my password and cannot sign in."
    )
]

for title, description in examples:

    st.markdown(
        f"""
        <div class="example-card">
            <strong>{title}</strong>
            <br>
            {description}
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# HOW IT WORKS
# ==========================================

st.divider()

st.markdown("## ⚙️ How It Works")

with st.expander("1. Dataset", expanded=False):
    st.write(
        "The app reads 90 fictional support requests "
        "from the existing tickets.csv file."
    )

with st.expander("2. Training", expanded=False):
    st.write(
        "The dataset is divided into 80% training data "
        "and 20% testing data using stratified sampling."
    )

with st.expander("3. TF-IDF Vectorization", expanded=False):
    st.write(
        "TF-IDF converts written support requests into "
        "numerical features that the machine learning "
        "model can understand."
    )

with st.expander("4. Logistic Regression", expanded=False):
    st.write(
        "Logistic Regression learns patterns from the "
        "training requests and predicts categories for "
        "new support messages."
    )

with st.expander("5. Model Evaluation", expanded=False):
    st.write(
        "The model is evaluated using separate fictional "
        "test examples. Accuracy measures performance "
        "on this test data, not confidence in individual "
        "predictions."
    )


# ==========================================
# DISCLAIMER AND FOOTER
# ==========================================

st.divider()

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may "
    "still receive a category."
)

st.markdown(
    """
    <div class="footer">
        HelpDesk AI | Machine Learning Classroom Project
        <br>
        Built with Streamlit, Pandas, and Scikit-learn
    </div>
    """,
    unsafe_allow_html=True
)
