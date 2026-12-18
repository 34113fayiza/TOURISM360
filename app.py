import os
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# =========================================================
# 1. PAGE SETTINGS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "tourism_features.csv"
MODEL_PATH = BASE_DIR / "models" / "best_tourism_model.pkl"
IMAGE_FOLDER = BASE_DIR / "images"
BANNER_PATH = IMAGE_FOLDER / "kerala_banner.jpg"

st.set_page_config(
    page_title="TOURISM360 | Kerala Tourism Intelligence",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="collapsed",  # Click the arrow at top-left to open the menu
)


# =========================================================
# 2. PROFESSIONAL NAVY, TEAL AND IVORY THEME
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --navy: #102A43;
        --navy-light: #193B56;
        --teal: #087E8B;
        --teal-dark: #06636D;
        --gold: #D6A84F;
        --ivory: #F7F5EF;
        --white: #FFFFFF;
        --muted: #627789;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: var(--ivory);
        color: var(--navy);
    }

    [data-testid="stHeader"] {
        background: rgba(247, 245, 239, 0.94);
    }

    .block-container {
        max-width: 1320px;
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        animation: pageEnter .45s ease-out;
    }

    @keyframes pageEnter {
        from { opacity: 0; transform: translateY(9px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Left slide-out navigation */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #102A43 0%, #193B56 100%);
        border-right: 1px solid rgba(255,255,255,.08);
    }

    section[data-testid="stSidebar"] * {
        color: #F7F5EF;
    }

    section[data-testid="stSidebar"] .stButton > button {
        background: rgba(255,255,255,.08);
        color: #F7F5EF;
        border: 1px solid rgba(255,255,255,.12);
        border-radius: 11px;
        text-align: left;
        font-weight: 600;
        padding: .72rem .9rem;
        transition: all .22s ease;
    }

    section[data-testid="stSidebar"] .stButton > button:hover {
        background: #087E8B;
        border-color: #087E8B;
        color: white;
        transform: translateX(3px);
    }

    .sidebar-brand {
        font-family: 'Manrope', sans-serif;
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: 1.5px;
        color: #FFFFFF;
        margin: .35rem 0 .15rem 0;
    }

    .sidebar-caption {
        color: #C4D4DE !important;
        font-size: .82rem;
        margin-bottom: 1.3rem;
    }

    .brand-title {
        font-family: 'Manrope', sans-serif;
        color: var(--navy);
        font-size: clamp(2.2rem, 5vw, 3.7rem);
        font-weight: 800;
        letter-spacing: 2px;
        text-align: center;
        margin: 0;
    }

    .brand-title span {
        color: var(--teal);
    }

    .brand-subtitle {
        text-align: center;
        color: var(--muted);
        font-size: 1rem;
        margin-top: -3px;
        margin-bottom: 1.35rem;
        letter-spacing: .25px;
    }

    .eyebrow {
        color: var(--teal);
        text-transform: uppercase;
        letter-spacing: 2px;
        font-size: .76rem;
        font-weight: 700;
        margin-bottom: .4rem;
    }

    .hero-copy {
        background: linear-gradient(115deg, #102A43 0%, #176477 100%);
        color: white;
        border-radius: 20px;
        padding: 28px 30px;
        margin: 22px 0 24px 0;
        box-shadow: 0 12px 28px rgba(16,42,67,.13);
    }

    .hero-copy h2 {
        color: white;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(1.45rem, 3vw, 2rem);
        margin: 0 0 8px 0;
    }

    .hero-copy p {
        color: #E4EEF1;
        margin: 0;
        line-height: 1.7;
    }

    .section-heading {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-size: 1.7rem;
        font-weight: 800;
        margin: 1.7rem 0 .35rem 0;
    }

    .section-subtitle {
        color: var(--muted);
        margin-bottom: 1rem;
    }

    .district-card {
        background: white;
        border: 1px solid #E4E9E8;
        border-radius: 16px;
        padding: 11px;
        margin-bottom: 14px;
        box-shadow: 0 5px 18px rgba(16,42,67,.055);
        transition: transform .2s ease, box-shadow .2s ease;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #E4E9E8;
        border-radius: 15px;
        padding: 16px 18px;
        box-shadow: 0 4px 15px rgba(16,42,67,.045);
    }

    div[data-testid="stMetricLabel"] {
        color: var(--muted);
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: var(--navy);
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
    }

    .stButton > button, .stFormSubmitButton > button {
        border-radius: 11px;
        border: 1px solid var(--teal);
        background: var(--teal);
        color: white;
        font-weight: 700;
        padding: .62rem .9rem;
        transition: all .22s ease;
    }

    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background: var(--teal-dark);
        border-color: var(--teal-dark);
        color: white;
        transform: translateY(-2px);
        box-shadow: 0 7px 16px rgba(8,126,139,.18);
    }

    .stButton > button:focus {
        color: white;
        border-color: var(--gold);
    }

    .result-panel {
        background: linear-gradient(120deg, #E4F2F0, #FFF9EA);
        border: 1px solid #D4E7E3;
        border-left: 5px solid var(--teal);
        border-radius: 15px;
        padding: 20px 22px;
        margin-top: 16px;
    }

    .notice {
        background: #FFF8E8;
        color: #70531C;
        border: 1px solid #F0DCA9;
        border-radius: 12px;
        padding: 12px 15px;
        font-size: .9rem;
    }

    .footer {
        text-align: center;
        color: var(--muted);
        border-top: 1px solid #DDE4E3;
        margin-top: 42px;
        padding-top: 20px;
        font-size: .88rem;
    }

    #MainMenu, footer { visibility: hidden; }

    @media (max-width: 700px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        .hero-copy { padding: 21px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. DISTRICT INFORMATION
# =========================================================

DISTRICTS = [
    "Alappuzha", "Ernakulam", "Idukki", "Kannur", "Kasaragod",
    "Kollam", "Kottayam", "Kozhikode", "Malappuram", "Palakkad",
    "Pathanamthitta", "Thiruvananthapuram", "Thrissur", "Wayanad",
]

DISTRICT_DESCRIPTIONS = {
    "Alappuzha": "Backwaters, houseboats and peaceful coastal scenery.",
    "Ernakulam": "Fort Kochi, islands, waterfronts and vibrant city life.",
    "Idukki": "Misty hills, tea plantations, forests and scenic dams.",
    "Kannur": "Beautiful beaches, historic forts and Theyyam traditions.",
    "Kasaragod": "Bekal Fort, quiet beaches and northern Kerala heritage.",
    "Kollam": "Ashtamudi Lake, backwaters and coastal landscapes.",
    "Kottayam": "Lush landscapes, lakes and plantation country.",
    "Kozhikode": "Beaches, food culture and historic landmarks.",
    "Malappuram": "Green hills, cultural heritage and local traditions.",
    "Palakkad": "Palakkad Fort, paddy fields and the Western Ghats.",
    "Pathanamthitta": "Forest landscapes, rivers and pilgrimage routes.",
    "Thiruvananthapuram": "The capital's heritage, museums and beaches.",
    "Thrissur": "Kerala's cultural centre, festivals and heritage.",
    "Wayanad": "Mountain scenery, waterfalls and wildlife.",
}


# =========================================================
# 4. LOAD DATA AND MODEL
# =========================================================

@st.cache_data
def load_dataset(path):
    data = pd.read_csv(path)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["date"]).copy()
    return data


@st.cache_resource
def load_trained_model(path):
    return joblib.load(path)


if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH.relative_to(BASE_DIR)}")
    st.info("Make sure tourism_features.csv is inside data/processed/.")
    st.stop()

if not MODEL_PATH.exists():
    st.error(f"Trained model not found: {MODEL_PATH.relative_to(BASE_DIR)}")
    st.info("Make sure best_tourism_model.pkl is inside models/.")
    st.stop()

try:
    df = load_dataset(str(DATA_PATH))
    model = load_trained_model(str(MODEL_PATH))
except Exception as error:
    st.error(f"Could not load the project data or model: {error}")
    st.stop()


# =========================================================
# 5. RESTORE DISTRICT LABELS AND PREPARE DAILY DATA
# =========================================================

district_dummy_columns = [
    column for column in df.columns if column.startswith("district_")
]

# Alappuzha is the reference district when drop_first=True was used.
df["district"] = "Alappuzha"

for column in district_dummy_columns:
    district_name = column.replace("district_", "", 1)
    df.loc[df[column].fillna(0).astype(int) == 1, "district"] = district_name

numeric_columns = [
    "total_visitors_est",
    "domestic_visitors_est",
    "foreign_visitors_est",
    "hotel_occupancy_pct_simulated",
    "avg_spend_inr_simulated",
    "rainfall_mm_simulated",
    "avg_temperature_c_simulated",
]
available_numeric_columns = [c for c in numeric_columns if c in df.columns]

district_daily = (
    df.groupby(["district", "date"], as_index=False)[available_numeric_columns]
    .mean()
    .sort_values(["district", "date"])
)


# =========================================================
# 6. SESSION STATE AND PAGE NAVIGATION
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "selected_district" not in st.session_state:
    st.session_state.selected_district = "Alappuzha"


def go_to(page_name, district_name=None):
    st.session_state.page = page_name
    if district_name is not None:
        st.session_state.selected_district = district_name
    st.rerun()


# The native Streamlit sidebar is the slide-out drawer.
# Use the small arrow at the top-left of the page to open/close it.
with st.sidebar:
    st.markdown('<div class="sidebar-brand">🌴 TOURISM360</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-caption">KERALA TOURISM INTELLIGENCE</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.caption("NAVIGATION")

    sidebar_items = [
        ("⌂  Home", "Home"),
        ("✧  Explore Districts", "Explore Districts"),
        ("▤  District Dashboard", "District Dashboard"),
        ("◈  Tourism Prediction", "Tourism Prediction"),
        ("▥  Tourism Insights", "Tourism Insights"),
        ("ⓘ  About Project", "About Project"),
    ]

    for label, destination in sidebar_items:
        if st.button(
            label,
            key=f"sidebar_{destination}",
            use_container_width=True,
        ):
            go_to(destination)

    st.markdown("---")
    st.markdown(
        '<div class="sidebar-caption">Academic project · 2026<br>Simulated learning dataset</div>',
        unsafe_allow_html=True,
    )


# =========================================================
# 7. WEBSITE BRANDING AND BANNER
# =========================================================

st.markdown(
    '<h1 class="brand-title">TOURISM<span>360</span> 🌴</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="brand-subtitle">Kerala Tourism Intelligence & Predictive Analytics</p>',
    unsafe_allow_html=True,
)

if BANNER_PATH.exists():
    st.image(str(BANNER_PATH), use_container_width=True)
else:
    st.info("Add images/kerala_banner.jpg to display the Kerala banner.")


# =========================================================
# 8. HOME PAGE
# =========================================================

if st.session_state.page == "Home":
    st.markdown(
        """
        <div class="hero-copy">
            <div class="eyebrow" style="color:#E8C779;">DISCOVER · EXPLORE · UNDERSTAND</div>
            <h2>Explore God's Own Country through data.</h2>
            <p>Discover tourism patterns across Kerala's 14 districts with interactive dashboards,
            visitor trends and machine-learning based estimates — all in one place.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_records = len(df)
    available_districts = district_daily["district"].nunique()
    date_min = district_daily["date"].min()
    date_max = district_daily["date"].max()

    metric1, metric2 = st.columns(2)
    metric1.metric("Dataset records", f"{total_records:,}")
    metric2.metric("Districts represented", f"{available_districts}")

    # Display the complete date range in a full-width card so Streamlit does not truncate it.
    date_period = (
        f"{date_min:%d %b %Y} – {date_max:%d %b %Y}"
        if pd.notna(date_min) and pd.notna(date_max)
        else "Not available"
    )
    st.markdown(
        f"""
        <div style="background:#FFFFFF; border:1px solid #E4E9ED; border-radius:12px;
                    padding:14px 18px; margin:10px 0 22px 0;">
            <div style="font-size:0.82rem; color:#627789; font-weight:600;">DATA PERIOD</div>
            <div style="font-size:1.15rem; color:#102A43; font-weight:700;
                        white-space:normal; overflow-wrap:anywhere;">{date_period}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Explore Kerala</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Choose a destination to view its tourism dashboard.</div>',
        unsafe_allow_html=True,
    )

    card_columns = st.columns(4)
    for index, district in enumerate(DISTRICTS):
        with card_columns[index % 4]:
            image_path = IMAGE_FOLDER / f"{district.lower()}.jpg"
            st.markdown('<div class="district-card">', unsafe_allow_html=True)

            if image_path.exists():
                st.image(str(image_path), use_container_width=True)
            else:
                st.markdown("### 🌿")
                st.caption(f"Add {district.lower()}.jpg to the images folder")

            st.markdown(f"**{district}**")
            st.caption(DISTRICT_DESCRIPTIONS[district])

            if st.button(
                "Explore district  →",
                key=f"home_explore_{district}",
                use_container_width=True,
            ):
                go_to("District Dashboard", district)

            st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# 9. EXPLORE DISTRICTS
# =========================================================

elif st.session_state.page == "Explore Districts":
    st.markdown('<div class="eyebrow">DESTINATIONS</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Explore all 14 districts</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Select a district to discover its visitor trends and tourism indicators.</div>',
        unsafe_allow_html=True,
    )

    card_columns = st.columns(4)
    for index, district in enumerate(DISTRICTS):
        with card_columns[index % 4]:
            image_path = IMAGE_FOLDER / f"{district.lower()}.jpg"
            st.markdown('<div class="district-card">', unsafe_allow_html=True)

            if image_path.exists():
                st.image(str(image_path), use_container_width=True)
            else:
                st.markdown("### 🌿")
                st.caption(f"Image not found: {district.lower()}.jpg")

            st.markdown(f"**{district}**")
            st.caption(DISTRICT_DESCRIPTIONS[district])

            if st.button(
                "View dashboard  →",
                key=f"explore_page_{district}",
                use_container_width=True,
            ):
                go_to("District Dashboard", district)

            st.markdown("</div>", unsafe_allow_html=True)


# =========================================================
# 10. DISTRICT DASHBOARD
# =========================================================

elif st.session_state.page == "District Dashboard":
    st.markdown('<div class="eyebrow">DISTRICT ANALYTICS</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">District Tourism Dashboard</div>', unsafe_allow_html=True)

    selected_index = (
        DISTRICTS.index(st.session_state.selected_district)
        if st.session_state.selected_district in DISTRICTS
        else 0
    )
    selected_district = st.selectbox(
        "Select a district",
        DISTRICTS,
        index=selected_index,
        key="district_dashboard_selector",
    )
    st.session_state.selected_district = selected_district

    district_data = district_daily[
        district_daily["district"] == selected_district
    ].sort_values("date").copy()

    image_path = IMAGE_FOLDER / f"{selected_district.lower()}.jpg"
    if image_path.exists():
        st.image(str(image_path), use_container_width=True)

    st.markdown(f"### 🌿 {selected_district}")
    st.write(DISTRICT_DESCRIPTIONS[selected_district])

    if district_data.empty:
        st.warning("No records were found for this district in the dataset.")
    else:
        total_visitors = district_data["total_visitors_est"].sum()
        average_daily = district_data["total_visitors_est"].mean()
        peak_daily = district_data["total_visitors_est"].max()

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Total estimated visitors", f"{total_visitors:,.0f}")
        metric2.metric("Average daily visitors", f"{average_daily:,.0f}")
        metric3.metric("Highest daily visitors", f"{peak_daily:,.0f}")

        st.markdown('<div class="section-heading">Tourist arrivals over time</div>', unsafe_allow_html=True)
        st.caption(
            "Daily total visitor estimates. Rising sections indicate increases between recorded dates; "
            "falling sections indicate decreases."
        )

        total_line = district_data.set_index("date")[["total_visitors_est"]]
        st.line_chart(
            total_line,
            y="total_visitors_est",
            x_label="Date",
            y_label="Estimated visitors",
            use_container_width=True,
        )

        st.markdown("### Domestic and foreign visitor trends")
        visitor_columns = [
            c for c in ["domestic_visitors_est", "foreign_visitors_est"]
            if c in district_data.columns
        ]
        if visitor_columns:
            visitor_line = district_data.set_index("date")[visitor_columns]
            st.line_chart(
                visitor_line,
                x_label="Date",
                y_label="Estimated visitors",
                use_container_width=True,
            )

        st.markdown("### District conditions")
        weather1, weather2, weather3 = st.columns(3)

        if "avg_temperature_c_simulated" in district_data.columns:
            weather1.metric(
                "Average temperature",
                f"{district_data['avg_temperature_c_simulated'].mean():.1f} °C",
            )
        if "rainfall_mm_simulated" in district_data.columns:
            weather2.metric(
                "Average rainfall",
                f"{district_data['rainfall_mm_simulated'].mean():.1f} mm",
            )
        if "hotel_occupancy_pct_simulated" in district_data.columns:
            weather3.metric(
                "Average hotel occupancy",
                f"{district_data['hotel_occupancy_pct_simulated'].mean():.1f}%",
            )

        with st.expander("View district data table"):
            st.dataframe(district_data, use_container_width=True)


# =========================================================
# 11. TOURISM PREDICTION
# =========================================================

elif st.session_state.page == "Tourism Prediction":
    st.markdown('<div class="eyebrow">MACHINE LEARNING</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Tourism Visitor Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Enter a date, district and tourism conditions to generate an experimental estimate.</div>',
        unsafe_allow_html=True,
    )

    prediction_district = st.selectbox(
        "Select district",
        DISTRICTS,
        key="prediction_district",
    )
    prediction_date = st.date_input(
        "Prediction date",
        value=date.today(),
        key="prediction_date",
    )

    left, right = st.columns(2)
    with left:
        st.markdown("#### Weather and tourism conditions")
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, value=10.0)
        temperature = st.number_input("Temperature (°C)", min_value=0.0, value=28.0)
        occupancy = st.number_input(
            "Hotel occupancy (%)",
            min_value=0.0,
            max_value=100.0,
            value=65.0,
        )
        spending = st.number_input("Average spending (INR)", min_value=0.0, value=2500.0)

    with right:
        st.markdown("#### Recent visitor information")
        lag_1 = st.number_input("Previous day visitors", min_value=0, value=1000)
        lag_7 = st.number_input("Visitors 7 days ago", min_value=0, value=1000)
        rolling_7 = st.number_input("7-day average visitors", min_value=0.0, value=1000.0)
        rolling_30 = st.number_input("30-day average visitors", min_value=0.0, value=1000.0)

    if st.button("Generate visitor estimate  →", key="generate_prediction", use_container_width=True):
        if not hasattr(model, "feature_names_in_"):
            st.error(
                "The saved model does not contain feature names. "
                "Please check how the model was trained and saved."
            )
        else:
            expected_features = list(model.feature_names_in_)
            input_row = {feature: 0 for feature in expected_features}

            weekday = prediction_date.weekday()
            month = prediction_date.month

            supplied_values = {
                "month": month,
                "year": prediction_date.year,
                "day": prediction_date.day,
                "weekday": weekday,
                "quarter": (month - 1) // 3 + 1,
                "is_weekend": int(weekday >= 5),
                "lag_1": lag_1,
                "lag_7": lag_7,
                "rolling_mean_7": rolling_7,
                "rolling_mean_30": rolling_30,
                "rainfall_mm_simulated": rainfall,
                "avg_temperature_c_simulated": temperature,
                "hotel_occupancy_pct_simulated": occupancy,
                "avg_spend_inr_simulated": spending,
            }

            for feature, value in supplied_values.items():
                if feature in input_row:
                    input_row[feature] = value

            district_feature = f"district_{prediction_district}"
            if district_feature in input_row:
                input_row[district_feature] = 1

            if month in [12, 1, 2]:
                season = "Winter"
            elif month in [3, 4, 5]:
                season = "Summer"
            elif month in [6, 7, 8, 9]:
                season = "Monsoon"
            else:
                season = "Post-Monsoon"

            season_feature = f"season_{season}"
            if season_feature in input_row:
                input_row[season_feature] = 1

            day_name = prediction_date.strftime("%A")
            day_feature = f"day_name_{day_name}"
            if day_feature in input_row:
                input_row[day_feature] = 1

            prediction_input = pd.DataFrame([input_row], columns=expected_features)

            try:
                prediction = max(0, round(float(model.predict(prediction_input)[0])))
                st.markdown(
                    f"""
                    <div class="result-panel">
                        <div class="eyebrow">PREDICTION RESULT</div>
                        <h2 style="color:#102A43; margin:.2rem 0;">{prediction:,}</h2>
                        <div style="color:#526B7A;">Estimated total visitors for {prediction_district}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(
                    "This is an experimental estimate from the saved machine-learning model, "
                    "not an official tourism forecast."
                )

                # Show the selected district's historical visitor trend below the estimate.
                historical_data = district_daily[
                    (district_daily["district"] == prediction_district)
                    & (district_daily["date"] < pd.Timestamp(prediction_date))
                ].sort_values("date")

                st.markdown("### Previous tourist arrivals")
                st.caption(
                    f"Historical estimated visitors in {prediction_district} before "
                    f"{prediction_date.strftime('%d %B %Y')}."
                )

                if not historical_data.empty:
                    historical_line = historical_data.set_index("date")[["total_visitors_est"]]
                    st.line_chart(
                        historical_line,
                        y="total_visitors_est",
                        x_label="Date",
                        y_label="Estimated visitors",
                        use_container_width=True,
                    )
                else:
                    st.info(
                        "No earlier visitor records are available for this district "
                        "before the selected prediction date."
                    )
            except Exception as error:
                st.error(f"Prediction could not be generated: {error}")


# =========================================================
# 12. TOURISM INSIGHTS
# =========================================================

elif st.session_state.page == "Tourism Insights":
    st.markdown('<div class="eyebrow">DATA EXPLORATION</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Tourism Insights</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">A quick overview of visitor estimates in the project dataset.</div>',
        unsafe_allow_html=True,
    )

    if not district_daily.empty:
        district_totals = (
            district_daily.groupby("district", as_index=False)["total_visitors_est"]
            .sum()
            .sort_values("total_visitors_est", ascending=False)
        )

        top_district = district_totals.iloc[0]
        col1, col2 = st.columns(2)
        col1.metric("Highest total in dataset", top_district["district"])
        col2.metric("Estimated visitors", f"{top_district['total_visitors_est']:,.0f}")

        st.markdown("### Estimated visitors by district")
        chart_data = district_totals.set_index("district")
        st.bar_chart(chart_data, y="total_visitors_est", use_container_width=True)

        if "date" in district_daily.columns:
            monthly_data = district_daily.copy()
            monthly_data["month_label"] = monthly_data["date"].dt.strftime("%b %Y")
            monthly_totals = (
                monthly_data.groupby("month_label")["total_visitors_est"]
                .sum()
                .reset_index()
            )
            st.markdown("### Monthly visitor trend")
            st.bar_chart(
                monthly_totals.set_index("month_label"),
                y="total_visitors_est",
                use_container_width=True,
            )

    st.markdown(
        '<div class="notice">Dataset note: the values used in this academic project are simulated '
        'educational data and should not be interpreted as official tourism statistics.</div>',
        unsafe_allow_html=True,
    )


# =========================================================
# 13. ABOUT PROJECT
# =========================================================

elif st.session_state.page == "About Project":
    st.markdown('<div class="eyebrow">ABOUT THE PLATFORM</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">About TOURISM360</div>', unsafe_allow_html=True)

    st.write(
        "TOURISM360 is an academic data science project that explores simulated tourism "
        "information for Kerala's 14 districts. It combines data preparation, analysis, "
        "visualisation and a machine-learning visitor estimation feature."
    )

    st.markdown("### Project modules")
    st.markdown(
        """
        - Data understanding and inspection
        - Data cleaning and preparation
        - Exploratory data analysis
        - Statistical analysis
        - Feature engineering
        - Machine-learning model training and evaluation
        - District-wise tourism trend dashboards
        - Interactive visitor estimation
        """
    )

    st.markdown("### Technologies")
    st.write("Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Streamlit")

    st.markdown(
        '<div class="notice">Important: this project uses simulated educational values. '
        'The displayed results are not official Kerala tourism statistics.</div>',
        unsafe_allow_html=True,
    )


# =========================================================
# 14. FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        <strong>TOURISM360 🌴</strong><br>
        Kerala Tourism Intelligence & Predictive Analytics<br>
        Academic Project · 2026
    </div>
    """,
    unsafe_allow_html=True,
)
