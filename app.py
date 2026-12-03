import sys
import streamlit as st
from src.exception import CustomException
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

# --- Page Configuration ---
st.set_page_config(
    page_title="House Price Prediction",
    layout="wide",
)

# --- Custom CSS Styling ---
st.markdown(
    """
    <style>
        /* Hide sidebar completely */
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"] {
            display: none !important;
        }

        /* Base app font size */
        .stApp, .stMarkdown, p, span, div {
            font-size: 1.15rem;
        }

        .main-header {
            font-size: 3.1rem !important;
            font-weight: 800 !important;
            color: #1E3A8A;
            line-height: 1.2 !important;
            margin-bottom: 0.4rem;
        }
        .sub-header {
            font-size: 1.4rem !important;
            color: #4B5563;
            line-height: 1.4 !important;
            margin-bottom: 2rem;
        }
        .section-title {
            font-size: 1.6rem !important;
            font-weight: 700 !important;
            color: #111827;
            margin-bottom: 1rem;
        }

        /* Target Streamlit widget labels reliably */
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        label[data-testid="stWidgetLabel"] {
            font-size: 1.28rem !important;
            font-weight: 600 !important;
            line-height: 1.35 !important;
        }

        /* Number input, selectbox, and slider value text */
        .stNumberInput input,
        [data-baseweb="select"] span,
        [data-baseweb="select"] div,
        [data-testid="stThumbValue"],
        [data-testid="stTickBarMin"],
        [data-testid="stTickBarMax"] {
            font-size: 1.22rem !important;
        }

        .result-card {
            background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%);
            border-left: 8px solid #2563EB;
            padding: 2rem 2.5rem;
            border-radius: 14px;
            margin-top: 1.6rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.07);
        }
        .result-label {
            font-size: 1.25rem !important;
            font-weight: 700 !important;
            color: #1E40AF;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .result-price {
            font-size: 3.4rem !important;
            font-weight: 800 !important;
            color: #0F172A;
            line-height: 1.2 !important;
            margin-top: 0.4rem;
        }

        button[kind="primaryFormSubmit"],
        div.stButton > button,
        div[data-testid="stFormSubmitButton"] > button {
            width: 100%;
            background-color: #2563EB !important;
            color: white !important;
            font-size: 1.35rem !important;
            font-weight: 700 !important;
            padding: 0.85rem 1.5rem !important;
            border-radius: 10px !important;
            border: none !important;
        }
        button[kind="primaryFormSubmit"]:hover,
        div.stButton > button:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {
            background-color: #1D4ED8 !important;
            color: white !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Header ---
st.markdown('<div class="main-header">House Price Prediction</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Configure property attributes below to estimate the house price</div>',
    unsafe_allow_html=True,
)

# --- Input Form ---
with st.form("house_price_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="section-title">Area & Rooms</div>', unsafe_allow_html=True)
        area = st.number_input(
            "Area (sq. ft.)",
            min_value=1650,
            max_value=16200,
            value=6000,
            step=100,
        )
        bedrooms = st.slider("Bedrooms", min_value=1, max_value=10, value=3)
        bathrooms = st.slider("Bathrooms", min_value=1, max_value=6, value=2)
        stories = st.slider("Stories (Floors)", min_value=1, max_value=5, value=2)
        parking = st.slider("Parking Spaces", min_value=0, max_value=5, value=1)

    with col2:
        st.markdown('<div class="section-title">Property Features</div>', unsafe_allow_html=True)
        mainroad = st.selectbox("Main Road Access", options=["yes", "no"], index=0)
        guestroom = st.selectbox("Guest Room", options=["yes", "no"], index=1)
        basement = st.selectbox("Basement", options=["yes", "no"], index=1)
        hotwaterheating = st.selectbox("Hot Water Heating", options=["yes", "no"], index=1)

    with col3:
        st.markdown('<div class="section-title">Comfort & Location</div>', unsafe_allow_html=True)
        airconditioning = st.selectbox("Air Conditioning", options=["yes", "no"], index=0)
        prefarea = st.selectbox("Preferred Area", options=["yes", "no"], index=0)
        furnishingstatus = st.selectbox(
            "Furnishing Status",
            options=["furnished", "semi-furnished", "unfurnished"],
            index=1,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    submitted = st.form_submit_button("Predict House Price")


if submitted:
    try:
        with st.spinner("Predicting"):
            data = CustomData(
                area=area,
                bedrooms=bedrooms,
                bathrooms=bathrooms,
                stories=stories,
                mainroad=mainroad,
                guestroom=guestroom,
                basement=basement,
                hotwaterheating=hotwaterheating,
                airconditioning=airconditioning,
                parking=parking,
                prefarea=prefarea,
                furnishingstatus=furnishingstatus,
            )
            pred_df = data.get_input_data_as_dataFrame()

            pipeline = PredictPipeline()
            prediction = pipeline.predict(pred_df)

            predicted_price = max(0.0, float(prediction[0]))

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Predicted House Price</div>
                <div class="result-price">
                    ৳ {predicted_price:,.2f}
                </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("📋 Submitted Input Summary"):
            st.dataframe(pred_df, use_container_width=True, hide_index=True)

    except Exception as e:
        st.error("Failed to generate a prediction.")
        with st.expander("Error Details"):
            st.exception(CustomException(e, sys))