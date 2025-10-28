# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Crop Yield vs Temperature", layout="wide")

# --- Paths (more robust fallback) ---
BASE_DIR = os.path.dirname(__file__) if "__file__" in globals() else os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")
# If the above relative paths don't exist, fallback to local 'data'/'models'
if not os.path.exists(DATA_DIR):
    DATA_DIR = os.path.join(BASE_DIR, "data")
if not os.path.exists(MODEL_DIR):
    MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

CROP_FILE = os.path.join(DATA_DIR, "crop_yield.csv")
TEMP_FILE = os.path.join(DATA_DIR, "GlobalLandTemperaturesByCountry.csv")
MODEL_FILE = os.path.join(MODEL_DIR, "crop_yield_model.pkl")

st.title("🌾 Crop Yield & Temperature Analysis — Prototype")
st.markdown("Interactive prototype: merge FAO crop data with global temperature and predict yield from temperature.")

# --- Utility: load datasets (with helpful errors) ---
@st.cache_data
def load_csv_with_message(path, friendly_name="file"):
    if not os.path.exists(path):
        st.error(f"{friendly_name} not found at: {path}")
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        st.error(f"Failed to read {friendly_name}: {e}")
        return None

crop_df = load_csv_with_message(CROP_FILE, "Crop data")
temp_raw = load_csv_with_message(TEMP_FILE, "Temperature data")

if crop_df is None or temp_raw is None:
    st.stop()

# --- Cleaning & preparing temp data (cached) ---
@st.cache_data
def prepare_temp(df):
    # keep required columns and compute yearly mean
    cols_needed = ['Country', 'dt', 'AverageTemperature']
    missing = [c for c in cols_needed if c not in df.columns]
    if missing:
        raise ValueError(f"Temperature file missing columns: {missing}")
    df = df[['Country', 'dt', 'AverageTemperature']].dropna(subset=['AverageTemperature'])
    df['Year'] = pd.to_datetime(df['dt'], errors='coerce').dt.year
    df = df.dropna(subset=['Year'])
    df['Year'] = df['Year'].astype(int)
    temp_year = df.groupby(['Country', 'Year'], as_index=False)['AverageTemperature'].mean()
    return temp_year

temp_df = prepare_temp(temp_raw)

# --- Clean crop data (basic) ---
@st.cache_data
def prepare_crop(df):
    df = df.rename(columns={col: col.strip() for col in df.columns})
    # rename common columns used earlier
    rename_map = {}
    if 'Area' in df.columns:
        rename_map['Area'] = 'Country'
    if 'Item' in df.columns:
        rename_map['Item'] = 'Crop'
    if 'Value' in df.columns:
        rename_map['Value'] = 'Yield'
    df = df.rename(columns=rename_map)
    # keep needed columns if present
    keep = [c for c in ['Country', 'Year', 'Crop', 'Yield'] if c in df.columns]
    if not keep:
        raise ValueError("Crop file doesn't contain expected columns (Country/Year/Crop/Yield).")
    df = df[keep].dropna()
    # ensure Year is int if present
    if 'Year' in df.columns:
        df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
        df = df.dropna(subset=['Year'])
        df['Year'] = df['Year'].astype(int)
    return df

crop_clean = prepare_crop(crop_df)

# --- Merge datasets ---
@st.cache_data
def merge_data(crop, temp):
    merged = pd.merge(crop, temp, on=['Country', 'Year'], how='inner')
    return merged

merged_df = merge_data(crop_clean, temp_df)
if merged_df.shape[0] == 0:
    st.warning("Merged dataframe is empty. Check that countries and years overlap between crop and temperature files.")
    st.write("Crop sample:")
    st.dataframe(crop_clean.head())
    st.write("Temp sample:")
    st.dataframe(temp_df.head())
    st.stop()

# --- Sidebar controls ---
st.sidebar.header("Controls & Inputs")

# Country & crop selectors (safer handling)
country_list = sorted(merged_df['Country'].unique().tolist())
if country_list:
    selected_country = st.sidebar.selectbox("Select Country", country_list, index=0)
else:
    st.sidebar.error("No countries available in merged data.")
    st.stop()

crop_list = sorted(merged_df[merged_df['Country'] == selected_country]['Crop'].unique().tolist())
if crop_list:
    selected_crop = st.sidebar.selectbox("Select Crop", crop_list, index=0)
else:
    selected_crop = None
    st.sidebar.info("No crop list for selected country (showing all crops).")

year_min, year_max = int(merged_df['Year'].min()), int(merged_df['Year'].max())
selected_year = st.sidebar.slider("Select Year (for sample prediction)", year_min, year_max, year_max)

# Model train / reload
st.sidebar.markdown("---")
train_button = st.sidebar.button("(Re)Train Model on merged data")
load_button = st.sidebar.button("Load existing model (if present)")

# --- Model: train or load (simple linear regression) ---
model = None
metrics = {}

def train_and_save_model(df, model_path):
    model_df = df[['AverageTemperature', 'Yield']].dropna()
    if model_df.shape[0] < 2:
        raise ValueError("Not enough data to train model.")
    X = model_df[['AverageTemperature']].values
    y = model_df['Yield'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    m = LinearRegression()
    m.fit(X_train, y_train)
    y_pred = m.predict(X_test)
    metrics_local = {
        'mae': float(mean_absolute_error(y_test, y_pred)),
        'mse': float(mean_squared_error(y_test, y_pred)),
        'r2': float(r2_score(y_test, y_pred))
    }
    joblib.dump(m, model_path)
    return m, metrics_local

# If model exists and user didn't explicitly click train or load, try auto-load
if os.path.exists(MODEL_FILE) and not train_button and not load_button:
    try:
        model = joblib.load(MODEL_FILE)
        st.sidebar.success("Loaded existing model.")
    except Exception as e:
        st.sidebar.error(f"Failed to load model: {e}")

if train_button:
    with st.spinner("Training model on merged data (may take a while)..."):
        try:
            model, metrics = train_and_save_model(merged_df, MODEL_FILE)
            st.sidebar.success("Model trained & saved.")
            st.sidebar.write("Metrics:", metrics)
        except Exception as e:
            st.sidebar.error(f"Training failed: {e}")

if load_button:
    if os.path.exists(MODEL_FILE):
        try:
            model = joblib.load(MODEL_FILE)
            st.sidebar.success("Model loaded.")
        except Exception as e:
            st.sidebar.error(f"Failed to load model: {e}")
    else:
        st.sidebar.warning("No saved model found. Train model first.")

# If no model yet, offer to train (single button)
if model is None:
    st.sidebar.warning("No model loaded. Click 'Train Model' to train using AverageTemperature -> Yield.")
    if st.sidebar.button("Train now"):
        with st.spinner("Training..."):
            try:
                model, metrics = train_and_save_model(merged_df, MODEL_FILE)
                st.sidebar.success("Model trained & saved.")
                st.sidebar.write("Metrics:", metrics)
            except Exception as e:
                st.sidebar.error(f"Training failed: {e}")

# --- Main layout ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Merged Data Preview")
    st.dataframe(merged_df.head(200))

    st.subheader("Correlation between AverageTemperature & Yield")
    corr = merged_df[['AverageTemperature', 'Yield']].corr()
    st.write(corr)

    st.subheader("Scatter: Temperature vs Yield (sample)")
    sample_n = min(2000, len(merged_df))
    fig, ax = plt.subplots(figsize=(8, 4))
    # avoid hue if too many unique countries (legend off for speed)
    sns.scatterplot(
        data=merged_df.sample(sample_n),
        x='AverageTemperature',
        y='Yield',
        hue='Country' if merged_df['Country'].nunique() <= 10 else None,
        legend=False,
        alpha=0.6,
        ax=ax
    )
    ax.set_xlabel("Avg Temperature (°C)")
    ax.set_ylabel("Yield")
    st.pyplot(fig)

    st.subheader(f"Yield Trend for {selected_country} — {selected_crop if selected_crop else 'All crops'}")
    subset = merged_df[merged_df['Country'] == selected_country]
    if selected_crop:
        subset = subset[subset['Crop'] == selected_crop]
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    sns.lineplot(data=subset, x='Year', y='Yield', hue='Crop' if not selected_crop else None, marker='o', ax=ax2)
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Yield")
    st.pyplot(fig2)

with col2:
    st.subheader("Predict Yield from Avg Temperature")
    st.write("Choose year / temp, then click Predict")
    # compute a safe default temperature
    default_temp_series = merged_df[(merged_df['Country'] == selected_country) & (merged_df['Year'] == selected_year)]['AverageTemperature']
    default_temp = float(default_temp_series.mean()) if not default_temp_series.empty else float(merged_df['AverageTemperature'].mean())
    input_temp = st.number_input("Average Temperature (°C)", value=default_temp)
    if st.button("Predict Yield"):
        if model is None:
            st.error("No model available. Please train the model first.")
        else:
            try:
                pred = model.predict(np.array([[input_temp]]))[0]
                st.success(f"Predicted Yield: {pred:.2f}")
                st.write("Model metrics (if available):", metrics if metrics else "Loaded model (metrics unavailable)")
            except Exception as e:
                st.error(f"Prediction failed: {e}")

    st.markdown("---")
    st.subheader("Model Metrics")
    if metrics:
        st.write(metrics)
    elif os.path.exists(MODEL_FILE):
        st.info("Model loaded from disk. Metrics may be shown if you trained in this app session.")
    else:
        st.info("Train a model to see metrics here.")

st.markdown("---")
st.caption("Note: This prototype uses only AverageTemperature as feature. Add rainfall, soil, irrigation etc. for practical predictions.")
