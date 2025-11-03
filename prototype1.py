import time
from typing import List
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors

FEATURE_COLUMNS = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_ms", "popularity"
]
N_RECOMMEND = 5

# ------------------------ Load Dataset -------------------------
@st.cache_data(show_spinner=False)
def load_dataset(uploaded_file, local_path: str = None) -> pd.DataFrame:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success(f"✅ CSV uploaded: {uploaded_file.name}")
    elif local_path is not None:
        df = pd.read_csv(local_path)
        st.success(f"✅ Loaded from local path: {local_path}")
    else:
        st.error("❌ Please upload a CSV or set a local_path")
        st.stop()

    required_cols = ["id", "name", "artists"] + FEATURE_COLUMNS
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error(f"❌ Missing required columns: {missing}")
        st.stop()
    else:
        st.success("✅ All required columns present")

    df["id"] = df["id"].astype(str)
    df["name"] = df["name"].astype(str)

    def artists_to_str(a):
        if pd.isna(a):
            return "Unknown"
        if isinstance(a, list):
            return ", ".join(a)
        s = str(a)
        if s.startswith("[") and s.endswith("]"):
            s = s.strip("[]").replace("'", "").replace('"', "")
            parts = [p.strip() for p in s.split(",") if p.strip()]
            return ", ".join(parts) if parts else s
        return s

    df["artists_display"] = df["artists"].apply(artists_to_str)
    return df

# ------------------------ Preprocessing -------------------------
@st.cache_data(show_spinner=False)
def preprocess_features(df: pd.DataFrame, feature_cols: List[str]):
    X = df[feature_cols].copy()
    st.subheader("📊 Preprocessing: Missing Values Before Fill")
    st.write(X.isna().sum())

    for c in X.columns:
        if X[c].dtype.kind in "bifc":
            X[c] = X[c].fillna(X[c].median())
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(X[c].median())

    st.subheader("📊 Preprocessing: Missing Values After Fill")
    st.write(X.isna().sum())

    st.subheader("📈 Normalization Check: Min/Max Before Scaling")
    st.write(X.describe().loc[["min", "max"]])

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X.values)

    st.subheader("📈 Normalization Check: Min/Max After Scaling")
    st.write(pd.DataFrame(X_scaled, columns=feature_cols).describe().loc[["min", "max"]])

    return X_scaled, scaler

# ------------------------ Model -------------------------
@st.cache_resource
def build_index(X_scaled: np.ndarray):
    nn = NearestNeighbors(n_neighbors=N_RECOMMEND + 1, metric="cosine")
    nn.fit(X_scaled)
    st.success("✅ NearestNeighbors index built (cosine similarity)")
    return nn

def get_recommendations(df, idx, nn, X_scaled, n_recommend=N_RECOMMEND):
    distances, indices = nn.kneighbors(X_scaled[idx:idx+1], n_neighbors=n_recommend+1)
    distances, indices = distances[0], indices[0]
    mask = indices != idx
    recs = df.iloc[indices[mask][:n_recommend]].copy()
    recs["similarity"] = 1 - distances[mask][:n_recommend]
    return recs[["id", "name", "artists_display", "similarity"]]

# ------------------------ UI -------------------------
st.set_page_config(page_title="TuneMatch — Prototype 1", layout="wide")
st.title("🎵 TuneMatch — Prototype 1")

with st.sidebar:
    st.header("📂 Data Input")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    local_path = r"D:\Jaishnu\SEM7\Software Eng\Project\tracks.csv"

df = load_dataset(uploaded_file, local_path)
st.success(f"Loaded dataset with {len(df):,} tracks")

X_scaled, scaler = preprocess_features(df, FEATURE_COLUMNS)
nn = build_index(X_scaled)

df["display_name"] = df["name"] + " — " + df["artists_display"]
options = df["display_name"].tolist()

st.subheader("🎯 Select a Song")
col1, col2 = st.columns([2, 1])
with col1:
    selected_display = st.selectbox("Pick a song", options)
    query_text = st.text_input("Or search by name/ID")

if query_text.strip():
    q = query_text.strip().lower()
    idx_match = df[df["id"].str.lower() == q].index
    if not len(idx_match):
        idx_match = df[df["name"].str.lower().str.contains(q)].index
    selected_idx = idx_match[0] if len(idx_match) else df[df["display_name"] == selected_display].index[0]
else:
    selected_idx = df[df["display_name"] == selected_display].index[0]

selected_row = df.loc[selected_idx]

st.subheader("🎵 Selected Song Details")
st.write(f"**{selected_row['name']}** — {selected_row['artists_display']}")
st.json({c: selected_row[c] for c in FEATURE_COLUMNS})

start_time = time.time()
recs = get_recommendations(df, selected_idx, nn, X_scaled)
elapsed = time.time() - start_time

st.subheader(f"🔥 Top {N_RECOMMEND} Recommendations")
st.write(f"⏱ Latency: {elapsed:.3f} seconds")
st.dataframe(recs)
