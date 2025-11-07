# prototype2_sqlite_visuals.py
"""
TuneMatch Prototype-2 (SQLite + Visualizations)

Features:
- SQLite backend (username, password, liked_songs pipe-separated)
- Signup/login UI
- Like / Clear liked songs persisted
- Last 5 recently liked songs shown
- Recommendations:
   • If liked songs exist → cosine similarity from avg liked vector
   • Else fallback to NearestNeighbors from selected song
- Visuals: Radar chart (Plotly), PCA + KMeans clusters (Plotly)
- My Profile (top-right): username, password, change password, liked songs
- Logout option
"""

import os
import time
import sqlite3
import urllib.parse
from typing import List

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

import plotly.graph_objects as go
import plotly.express as px

# ------------------------ Config ------------------------
FEATURE_COLUMNS = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_ms", "popularity"
]
RADAR_FEATURES = ["danceability", "energy", "acousticness", "instrumentalness", "liveness", "valence"]
DB_FILE = "users.db"
N_RECOMM_DEFAULT = 5

st.set_page_config(page_title="TuneMatch Prototype 2", page_icon="🎵", layout="wide")

# ------------------------ CSS ------------------------
st.markdown(
    """
    <style>
    .main { background-color: #f8f9fb; }
    .stButton>button {
        border-radius: 10px; padding: 0.6em 1.2em; font-weight: 600;
        background: linear-gradient(90deg, #6a11cb 0%, #2575fc 100%);
        color: white; border: none;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #2575fc 0%, #6a11cb 100%);
        color: #fff;
    }
    .recommend-card {
        padding: 1rem; border-radius: 12px; background: white;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08); margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------ Database ------------------------
def init_db():
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password TEXT NOT NULL,
            liked_songs TEXT DEFAULT ''
        )
    """)
    conn.commit()
    conn.close()


def add_user(username: str, password: str) -> bool:
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    try:
        cur.execute("INSERT INTO users (username, password, liked_songs) VALUES (?, ?, ?)", (username, password, ""))
        conn.commit()
        success = True
    except sqlite3.IntegrityError:
        success = False
    conn.close()
    return success


def authenticate(username: str, password: str) -> bool:
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("SELECT 1 FROM users WHERE username=? AND password=?", (username, password))
    row = cur.fetchone()
    conn.close()
    return row is not None


def get_user(username: str):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("SELECT username, password, liked_songs FROM users WHERE username=?", (username,))
    row = cur.fetchone()
    conn.close()
    return row


def update_password(username: str, new_password: str):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("UPDATE users SET password=? WHERE username=?", (new_password, username))
    conn.commit()
    conn.close()


def get_liked_songs_ids(username: str) -> List[str]:
    user = get_user(username)
    if not user:
        return []
    liked = user[2] or ""
    return [s for s in liked.split("|") if s]


def update_liked_songs(username: str, new_song_id: str):
    liked = get_liked_songs_ids(username)
    if new_song_id not in liked:
        liked.append(new_song_id)
    liked_str = "|".join(liked)
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("UPDATE users SET liked_songs=? WHERE username=?", (liked_str, username))
    conn.commit()
    conn.close()


def clear_liked_songs(username: str):
    conn = sqlite3.connect(DB_FILE)
    cur = conn.cursor()
    cur.execute("UPDATE users SET liked_songs='' WHERE username=?", (username,))
    conn.commit()
    conn.close()

# ------------------------ Auth UI ------------------------
def login_page():
    st.title("🎵 TuneMatch Login")
    choice = st.radio("Select option:", ["Login", "Sign Up"], horizontal=True)

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if choice == "Login":
        if st.button("Login"):
            if authenticate(username, password):
                st.session_state["logged_in"] = True
                st.session_state["username"] = username
                st.success(f"Welcome back, {username}! 🎉")
                st.rerun()
            else:
                st.error("Invalid username or password")
    else:
        if st.button("Create Account"):
            if not username or not password:
                st.error("Please provide both username and password.")
            elif add_user(username, password):
                st.success("✅ Account created! You can now log in.")
            else:
                st.error("Username already exists.")

# ------------------------ Dataset ------------------------
@st.cache_data(show_spinner=False)
def load_dataset(uploaded_file, local_path=None) -> pd.DataFrame:
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success(f"Uploaded CSV: {uploaded_file.name}")
    elif local_path and os.path.exists(local_path):
        df = pd.read_csv(local_path)
        st.sidebar.success(f"Loaded dataset from {local_path}")
    else:
        st.sidebar.warning("Upload a dataset to proceed.")
        st.stop()

    df.columns = df.columns.str.strip()
    required = ["id", "name", "artists"] + FEATURE_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        st.stop()

    df["id"] = df["id"].astype(str)
    df["artists_display"] = df["artists"].apply(lambda x: str(x).replace("[", "").replace("]", "").replace("'", ""))
    df["display_name"] = df["name"] + " — " + df["artists_display"]
    return df


@st.cache_data(show_spinner=False)
def preprocess_features(df):
    X = df[FEATURE_COLUMNS].copy()
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(X[c].median())
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X.values)
    return X_scaled, scaler


@st.cache_resource
def build_index(X_scaled, n_neighbors, metric):
    nn = NearestNeighbors(n_neighbors=min(n_neighbors, len(X_scaled)), metric=metric)
    nn.fit(X_scaled)
    return nn

# ------------------------ Recommendation ------------------------
# Creation of the spotify link for the selected songs
def make_spotify_link(name, artists):
    q = urllib.parse.quote(f"{name} {artists}")
    return f"https://open.spotify.com/search/{q}"

# Creation of the youtube link for the selected songs
def make_youtube_link(name, artists):
    q = urllib.parse.quote(f"{name} {artists}")
    return f"https://www.youtube.com/results?search_query={q}"


def get_recommendations_from_likes(df, liked_ids, X_scaled, scaler, top_n=5):
    if not liked_ids:
        return pd.DataFrame()
    liked_mask = df["id"].isin(liked_ids)
    liked_idxs = df[liked_mask].index.to_numpy()
    avg_vec = X_scaled[liked_idxs].mean(axis=0).reshape(1, -1)
    sims = cosine_similarity(avg_vec, X_scaled)[0]
    df_sim = df.copy()
    df_sim["similarity"] = sims
    df_sim = df_sim[~df_sim["id"].isin(liked_ids)].sort_values("similarity", ascending=False).head(top_n)
    df_sim["spotify_link"] = df_sim.apply(lambda r: make_spotify_link(r["name"], r["artists_display"]), axis=1)
    df_sim["youtube_link"] = df_sim.apply(lambda r: make_youtube_link(r["name"], r["artists_display"]), axis=1)
    return df_sim


def get_recommendations_nn(df, idx, nn, X_scaled, n_recommend):
    distances, indices = nn.kneighbors(X_scaled[idx:idx+1], n_neighbors=n_recommend+1)
    indices = indices[0][1:]
    distances = distances[0][1:]
    recs = df.iloc[indices].copy().reset_index(drop=True)
    recs["similarity"] = (1 - distances).round(4)
    recs["spotify_link"] = recs.apply(lambda r: make_spotify_link(r["name"], r["artists_display"]), axis=1)
    recs["youtube_link"] = recs.apply(lambda r: make_youtube_link(r["name"], r["artists_display"]), axis=1)
    return recs

# ------------------------ Visuals ------------------------
def radar_chart(selected_row, recs,n_recommend):
    cats = RADAR_FEATURES + [RADAR_FEATURES[0]]
    fig = go.Figure()
    vals = [selected_row[f] for f in RADAR_FEATURES]
    fig.add_trace(go.Scatterpolar(r=vals+[vals[0]], theta=cats, fill="toself", name=selected_row["name"]))
    for _, r in recs.head(n_recommend).iterrows():
        rv = [r[f] for f in RADAR_FEATURES]
        fig.add_trace(go.Scatterpolar(r=rv+[rv[0]], theta=cats, fill="toself", name=r["name"]))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), showlegend=True)
    return fig


def pca_kmeans_chart(X_scaled, df, selected_idx, n_clusters=5):
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    kmeans = KMeans(n_clusters=min(n_clusters, len(X_pca)), random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_pca)
    plot_df = pd.DataFrame({"x": X_pca[:,0], "y": X_pca[:,1], "cluster": labels, "name": df["display_name"]})
    fig = px.scatter(plot_df, x="x", y="y", color="cluster", hover_data=["name"])
    sel = plot_df.iloc[selected_idx]
    fig.add_trace(go.Scatter(x=[sel.x], y=[sel.y], mode="markers+text", marker=dict(size=14, color="black", symbol="star"), text=["Selected"]))
    return fig

# ------------------------ Profile ------------------------
def profile_dropdown(df):
    username = st.session_state.get("username", "")
    user = get_user(username)
    if not user:
        return
    with st.sidebar.expander("👤 My Profile", expanded=False):
        st.write(f"**Username:** {user[0]}")
        st.write(f"**Password:** {user[1]}")
        liked_ids = get_liked_songs_ids(username)
        if liked_ids:
            st.write("**Last 5 liked:**")
            for lid in liked_ids[-5:]:
                track = df[df["id"] == lid]
                st.write("- " + (track["display_name"].values[0] if not track.empty else lid))
        else:
            st.info("No liked songs yet.")

        new_pass = st.text_input("New Password", type="password")
        if st.button("Change Password"):
            if new_pass:
                update_password(username, new_pass)
                st.success("Password updated. Please log in again.")
                st.session_state.clear()
                st.rerun()

        if st.button("🚪 Logout"):
            st.session_state.clear()
            st.rerun()

# ------------------------ Main ------------------------
def main_app():
    st.title("🎶 TuneMatch Prototype 2")

    uploaded_file = st.sidebar.file_uploader("Upload dataset", type=["csv"])
    local_path = st.sidebar.text_input("Or dataset path", "")
    n_recommend = st.sidebar.number_input("Recommendations", 1, 20, N_RECOMM_DEFAULT)
    metric = st.sidebar.selectbox("NN metric", ["cosine", "euclidean", "manhattan"])
    n_clusters = st.sidebar.slider("Clusters", 2, 10, 5)

    df = load_dataset(uploaded_file, local_path if local_path.strip() else None)
    X_scaled, scaler = preprocess_features(df)
    nn = build_index(X_scaled, n_recommend+1, metric)

    profile_dropdown(df)

    st.subheader("🎯 Pick a song")
    selected_display = st.selectbox("Select a song", df["display_name"])
    selected_idx = df[df["display_name"] == selected_display].index[0]
    selected_row = df.loc[selected_idx]

    if st.session_state.get("logged_in"):
        username = st.session_state["username"]
        c1, c2 = st.columns(2)
        if c1.button("❤️ Like this song"):
            update_liked_songs(username, selected_row["id"])
            st.rerun()
        if c2.button("🗑 Clear liked"):
            clear_liked_songs(username)
            st.rerun()

    if st.session_state.get("logged_in"):
        liked_ids = get_liked_songs_ids(st.session_state["username"])
        if liked_ids:
            recs = get_recommendations_from_likes(df, liked_ids, X_scaled, scaler, top_n=n_recommend)
            used = "Liked songs"
        else:
            recs = get_recommendations_nn(df, selected_idx, nn, X_scaled, n_recommend)
            used = "Selected song"
    else:
        recs = get_recommendations_nn(df, selected_idx, nn, X_scaled, n_recommend)
        used = "Selected song"

    st.subheader(f"🔥 Top {n_recommend} Recommendations ({used})")
    for i, r in recs.iterrows():
        st.markdown(
            f"""
            <div class="recommend-card">
                <h4>#{i+1}: {r['name']} — {r['artists_display']}</h4>
                <p>Similarity: <b>{r['similarity']}</b></p>
                <a href="{r['spotify_link']}" target="_blank">🎧 Spotify</a> |
                <a href="{r['youtube_link']}" target="_blank">📺 YouTube</a>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("📊 Visual Insights")
    t1, t2 = st.tabs(["Radar", "PCA + KMeans"])
    with t1:
        st.plotly_chart(radar_chart(selected_row, recs,n_recommend), use_container_width=True)
    with t2:
        st.plotly_chart(pca_kmeans_chart(X_scaled, df, selected_idx, n_clusters), use_container_width=True)


# ------------------------ Entrypoint ------------------------
if __name__ == "__main__":
    init_db()
    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False
    if "username" not in st.session_state:
        st.session_state["username"] = ""

    if not st.session_state["logged_in"]:
        login_page()
    else:
        main_app()
