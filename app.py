
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "hyderabad_house_price_model.pkl"
DATA_PATH = BASE_DIR / "cleaned_data.csv"


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Hyderabad House Price Prediction",
    page_icon="🏠",
    layout="wide"
)


# ==========================================
# 3. LOAD MODEL AND DATASET
# ==========================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    # Rename original columns
    data = data.rename(columns={
        "title": "house_type",
        "total_insqft": "total_sqft",
        "price(L)": "price"
    })

    # Convert numeric columns
    data["total_sqft"] = pd.to_numeric(
        data["total_sqft"], errors="coerce"
    )

    data["bedrooms"] = pd.to_numeric(
        data["bedrooms"], errors="coerce"
    )

    data["price"] = pd.to_numeric(
        data["price"], errors="coerce"
    )

    # Remove missing values
    data = data.dropna(
        subset=[
            "house_type",
            "location",
            "total_sqft",
            "bedrooms",
            "type_house",
            "price"
        ]
    )

    # Remove invalid records
    data = data[
        (data["total_sqft"] > 0) &
        (data["bedrooms"] > 0) &
        (data["price"] > 0)
    ].copy()

    # Clean categorical columns
    for col in ["house_type", "location", "type_house"]:
        data[col] = data[col].astype(str).str.strip()

    data = data[
        (data["house_type"] != "") &
        (data["location"] != "") &
        (data["type_house"] != "")
    ].copy()

    return data


# Load project files
try:
    model = load_model()
    df = load_data()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


# ==========================================
# 4. CHECK REQUIRED COLUMNS
# ==========================================

required_columns = [
    "house_type",
    "location",
    "total_sqft",
    "bedrooms",
    "type_house"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(f"Missing columns: {missing_columns}")
    st.write("Available columns:", df.columns.tolist())
    st.stop()

if df.empty:
    st.error("No valid property records found.")
    st.stop()


# ==========================================
# 5. APPLICATION HEADER
# ==========================================

st.title("🏠 Hyderabad House Price Prediction")

st.write(
    "Estimate residential property prices in Hyderabad "
    "using Machine Learning."
)

st.caption("Machine Learning Algorithm: Linear Regression")

st.divider()


# ==========================================
# 6. HOUSE TYPE AND LOCATION
# ==========================================

st.subheader("Enter Property Details")

col1, col2 = st.columns(2)

with col1:

    house_types = sorted(
        df["house_type"].unique().tolist()
    )

    house_type = st.selectbox(
        "Select House Type",
        house_types
    )

    house_df = df[
        df["house_type"] == house_type
    ]

    locations = sorted(
        house_df["location"].unique().tolist()
    )

    location = st.selectbox(
        "Select Location",
        locations
    )


# ==========================================
# 7. PROPERTY CATEGORY
# ==========================================

with col2:

    location_df = house_df[
        house_df["location"] == location
    ]

    categories = sorted(
        location_df["type_house"].unique().tolist()
    )

    type_house = st.selectbox(
        "Select Property Category",
        categories
    )


# Filter selected property combination
matching_df = location_df[
    location_df["type_house"] == type_house
].copy()

if matching_df.empty:
    st.warning("No matching property records found.")
    st.stop()


# ==========================================
# 8. CLEAN NUMERIC VALUES
# ==========================================

matching_df["total_sqft"] = pd.to_numeric(
    matching_df["total_sqft"],
    errors="coerce"
)

matching_df["bedrooms"] = pd.to_numeric(
    matching_df["bedrooms"],
    errors="coerce"
)

matching_df = matching_df.dropna(
    subset=["total_sqft", "bedrooms"]
)

matching_df = matching_df[
    (matching_df["total_sqft"] > 0) &
    (matching_df["bedrooms"] > 0)
].copy()

if matching_df.empty:
    st.warning(
        "No valid area and bedroom records for this selection. "
        "Please choose another property combination."
    )
    st.stop()


# ==========================================
# 9. AREA AND BEDROOM INPUTS
# ==========================================

st.divider()

st.subheader("Property Specifications")

min_sqft = float(matching_df["total_sqft"].min())
max_sqft = float(matching_df["total_sqft"].max())

available_bedrooms = sorted(
    matching_df["bedrooms"].astype(int).unique().tolist()
)

if min_sqft <= 0 or max_sqft <= 0:
    st.error("Invalid square footage values.")
    st.stop()

col3, col4 = st.columns(2)

with col3:

    if min_sqft == max_sqft:

        total_sqft = st.number_input(
            "Total Area (Square Feet)",
            min_value=min_sqft,
            max_value=max_sqft,
            value=min_sqft
        )

    else:

        total_sqft = st.number_input(
            "Total Area (Square Feet)",
            min_value=min_sqft,
            max_value=max_sqft,
            value=min(max(1500.0, min_sqft), max_sqft),
            step=50.0
        )


with col4:

    bedrooms = st.selectbox(
        "Number of Bedrooms",
        available_bedrooms
    )


# ==========================================
# 10. FEATURE ENGINEERING
# ==========================================

area_per_bedroom = total_sqft / bedrooms

st.info(
    f"Area per Bedroom: {area_per_bedroom:.2f} sqft"
)


# ==========================================
# 11. PREDICTION
# ==========================================

st.divider()

if st.button(
    "Predict House Price",
    type="primary",
    use_container_width=True
):

    input_data = pd.DataFrame({

        "house_type": [house_type],

        "location": [location],

        "total_sqft": [total_sqft],

        "bedrooms": [bedrooms],

        "type_house": [type_house],

        "area_per_bedroom": [area_per_bedroom]

    })

    try:

        # Check model feature compatibility if available
        if hasattr(model, "feature_names_in_"):

            expected_features = list(model.feature_names_in_)

            if set(input_data.columns) != set(expected_features):
                st.error(
                    "Input features do not match model training features."
                )
                st.write("Expected:", expected_features)
                st.write("Received:", input_data.columns.tolist())
                st.stop()

            input_data = input_data[expected_features]

        prediction = float(
            model.predict(input_data)[0]
        )

        st.subheader("Estimated House Price")

        if prediction <= 0:

            st.warning(
                "The model predicted a negative or zero price. "
                "Please check the property details and model."
            )

        else:

            st.success("Prediction completed successfully!")

            st.markdown(
                f"## ₹ {prediction:,.2f} Lakhs"
            )

            st.write(
                f"Approximate amount: ₹ {prediction * 100000:,.0f}"
            )

            st.info(
                "This is an estimated price, not a guaranteed market value."
            )

            with st.expander("View Property Details"):

                st.dataframe(
                    input_data,
                    use_container_width=True
                )

    except Exception as e:

        st.error(f"Prediction error: {e}")


# ==========================================
# 12. PROJECT INFORMATION
# ==========================================

st.divider()

st.subheader("About This Project")

col5, col6, col7 = st.columns(3)

with col5:
    st.metric("Algorithm", "Linear Regression")

with col6:
    st.metric("R² Score", "80.40%")

with col7:
    st.metric("MAE", "₹52.71 Lakhs")

st.write("""
**Technologies Used**

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Machine Learning
""")

st.caption(
    "Hyderabad House Price Prediction | Machine Learning Project"
)
