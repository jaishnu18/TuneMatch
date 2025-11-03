"""
TuneMatch Prototype-2 (Full Implementation with Enhanced UI)

Features:
- Persistent users CSV (username, password, liked_songs pipe-separated)
- Signup/login UI
- "Like this song" button updates users.csv
- "Clear Liked Songs" resets liked_songs
- Last 5 recently liked songs shown
- Recommendations:
   • If liked songs exist → cosine similarity from average liked vector
   • Else fallback to NearestNeighbors from selected song
- Visuals: Radar chart, PCA+KMeans clusters
- Interactive, modernized UI
"""

import os
import time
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

# ------------------------ Configuration ------------------------
FEATURE_COLUMNS = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_ms", "popularity"
]
RADAR_FEATURES = ["danceability", "energy", "acousticness", "instrumentalness", "liveness", "valence"]
USER_DB_FILE = "users.csv"
N_RECOMM_DEFAULT = 5

st.set_page_config(page_title="TuneMatch — Prototype 2", layout="wide", page_icon="🎵")

# ------------------------ Custom CSS ------------------------
st.markdown(
    """
    <style>
    .main {
        background-color: #f7f9fc;
    }
    .stButton>button {
        border-radius: 10px;
        padding: 0.6em 1.2em;
        font-weight: 600;
        background: linear-gradient(90deg, #6a11cb 0%, #2575fc 100%);
        color: white;
        border: none;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #2575fc 0%, #6a11cb 100%);
        color: #fff;
    }
    .recommend-card {
        padding: 1rem;
        border-radius: 12px;
        background: white;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------ User DB Helpers ------------------------
def init_users_file():
    if not os.path.exists(USER_DB_FILE):
        df = pd.DataFrame(columns=["username", "password", "liked_songs"])
        df.to_csv(USER_DB_FILE, index=False)

def load_users() -> pd.DataFrame:
    init_users_file()
    try:
        df = pd.read_csv(USER_DB_FILE)
    except Exception:
        df = pd.DataFrame(columns=["username", "password", "liked_songs"])
    for c in ["username", "password", "liked_songs"]:
        if c not in df.columns:
            df[c] = ""
    df["liked_songs"] = df["liked_songs"].fillna("").astype(str)
    return df

def save_users(df: pd.DataFrame):
    df = df.loc[:, ["username", "password", "liked_songs"]]
    df.to_csv(USER_DB_FILE, index=False)

def save_user(username: str, password: str) -> bool:
    users = load_users()
    if username in users["username"].values:
        return False
    new_row = pd.DataFrame([[username, password, ""]], columns=["username", "password", "liked_songs"])
    users = pd.concat([users, new_row], ignore_index=True)
    save_users(users)
    return True

def authenticate(username: str, password: str) -> bool:
    users = load_users()
    row = users[(users["username"] == username) & (users["password"] == password)]
    return not row.empty

def get_liked_songs_ids(username: str) -> List[str]:
    users = load_users()
    row = users[users["username"] == username]
    if row.empty:
        return []
    liked = row.iloc[0]["liked_songs"]
    if not isinstance(liked, str) or liked == "":
        return []
    return [s for s in liked.split("|") if s]

def update_liked_songs_for_user(username: str, new_song_id: str):
    users = load_users()
    idxs = users[users["username"] == username].index
    if len(idxs) == 0:
        users = pd.concat([users, pd.DataFrame([[username, "", new_song_id]],
                                               columns=["username", "password", "liked_songs"])], ignore_index=True)
        save_users(users)
        return
    idx = idxs[0]
    existing = users.at[idx, "liked_songs"]
    liked_list = existing.split("|") if isinstance(existing, str) and existing else []
    if new_song_id not in liked_list:
        liked_list.append(new_song_id)
    users.at[idx, "liked_songs"] = "|".join(liked_list)
    save_users(users)

def clear_liked_songs_for_user(username: str):
    users = load_users()
    idxs = users[users["username"] == username].index
    if len(idxs) == 0:
        return
    idx = idxs[0]
    users.at[idx, "liked_songs"] = ""
    save_users(users)

# ------------------------ Login / Signup UI ------------------------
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
            elif save_user(username, password):
                st.success("✅ Account created! You can now log in.")
            else:
                st.error("Username already exists.")

# ------------------------ Dataset + Preprocessing Helpers ------------------------
@st.cache_data(show_spinner=False)
def load_dataset(uploaded_file, local_path: str = None) -> pd.DataFrame:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success(f"Uploaded CSV: {uploaded_file.name}")
    elif local_path:
        if os.path.exists(local_path):
            df = pd.read_csv(local_path)
            st.sidebar.success(f"Loaded: {local_path}")
        else:
            st.sidebar.error(f"Not found: {local_path}")
            st.stop()
    else:
        st.sidebar.info("Upload CSV or set local path.")
        st.stop()

    df.columns = df.columns.str.strip()
    required = ["id", "name", "artists"] + FEATURE_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error(f"Missing required columns: {missing}")
        st.stop()

    df["id"] = df["id"].astype(str)
    df["name"] = df["name"].astype(str)

    def artists_to_str(a):
        if pd.isna(a): return "Unknown"
        if isinstance(a, list): return ", ".join(a)
        s = str(a)
        if s.startswith("[") and s.endswith("]"):
            s = s.strip("[]").replace("'", "").replace('"', "")
            parts = [p.strip() for p in s.split(",") if p.strip()]
            return ", ".join(parts) if parts else s
        return s

    df["artists_display"] = df["artists"].apply(artists_to_str)
    df["display_name"] = df["name"] + " — " + df["artists_display"]
    return df

@st.cache_data(show_spinner=False)
def preprocess_features(df: pd.DataFrame, feature_cols: List[str]):
    X = df[feature_cols].copy()
    for c in X.columns:
        if X[c].dtype.kind in "bifc":
            X[c] = X[c].fillna(X[c].median())
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(X[c].median())
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X.values)
    return X_scaled, scaler

@st.cache_resource
def build_index(X_scaled: np.ndarray, n_neighbors: int, metric: str):
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric=metric)
    nn.fit(X_scaled)
    return nn

# ------------------------ Recommendation Functions ------------------------
def get_recommendations_nn(df, idx, nn, X_scaled, n_recommend):
    distances, indices = nn.kneighbors(X_scaled[idx:idx+1], n_neighbors=n_recommend+1)
    distances, indices = distances[0], indices[0]
    mask = indices != idx
    chosen_indices = indices[mask][:n_recommend]
    chosen_distances = distances[mask][:n_recommend]
    recs = df.iloc[chosen_indices].copy().reset_index(drop=True)
    recs["similarity"] = (1.0 - chosen_distances).round(4)
    recs["spotify_link"] = recs.apply(lambda r: make_spotify_link(r["name"], r["artists_display"]), axis=1)
    recs["youtube_link"] = recs.apply(lambda r: make_youtube_link(r["name"], r["artists_display"]), axis=1)
    return recs

def get_recommendations_from_likes(df, liked_ids, X_scaled, scaler, top_n=5):
    if not liked_ids: return pd.DataFrame()
    liked_mask = df["id"].isin(liked_ids)
    if liked_mask.sum() == 0: return pd.DataFrame()
    liked_idxs = df[liked_mask].index.to_numpy()
    avg_vec = X_scaled[liked_idxs].mean(axis=0).reshape(1, -1)
    similarities = cosine_similarity(avg_vec, X_scaled)[0]
    df_sim = df.copy()
    df_sim["similarity"] = similarities
    df_sim = df_sim[~df_sim["id"].isin(liked_ids)].copy()
    df_sim = df_sim.sort_values("similarity", ascending=False).head(top_n).reset_index(drop=True)
    df_sim["spotify_link"] = df_sim.apply(lambda r: make_spotify_link(r["name"], r["artists_display"]), axis=1)
    df_sim["youtube_link"] = df_sim.apply(lambda r: make_youtube_link(r["name"], r["artists_display"]), axis=1)
    df_sim["similarity"] = df_sim["similarity"].round(4)
    return df_sim

# ------------------------ Helpers ------------------------
# Creation of the spotify link for the selected songs
def make_spotify_link(name, artists):
    q = urllib.parse.quote(f"{name} {artists}")
    return f"https://open.spotify.com/search/{q}"

# Creation of the youtube link for the selected songs
def make_youtube_link(name, artists):
    q = urllib.parse.quote(f"{name} {artists}")
    return f"https://www.youtube.com/results?search_query={q}"

def safe_get(row, col, default=0.0):
    return row.get(col, default) if isinstance(row, pd.Series) else default

# ------------------------ Visualization ------------------------
def build_radar_figure(selected_row, recs, features):
    cats = list(features) + [features[0]]
    fig = go.Figure()
    sel_vals = [safe_get(selected_row, f, 0) for f in features]
    fig.add_trace(go.Scatterpolar(r=sel_vals+[sel_vals[0]], theta=cats, fill="toself", name=f"Selected: {selected_row['name']}"))
    for _, r in recs.iterrows():
        vals = [safe_get(r, f, 0) for f in features]
        fig.add_trace(go.Scatterpolar(r=vals+[vals[0]], theta=cats, fill="toself", name=r["name"]))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0,1])), showlegend=True)
    return fig

def build_pca_kmeans_figure(X_scaled, df, selected_idx, n_clusters=5):
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_pca)
    plot_df = pd.DataFrame({"x": X_pca[:,0], "y": X_pca[:,1], "cluster": labels, "name": df["display_name"]})
    fig = px.scatter(plot_df, x="x", y="y", color="cluster", hover_data=["name"])
    fig.add_trace(go.Scatter(x=[plot_df.loc[selected_idx,"x"]], y=[plot_df.loc[selected_idx,"y"]],
                             mode="markers+text", marker=dict(size=14, color="black", symbol="star"),
                             text=["Selected"], textposition="top center", name="Selected"))
    return fig

# ------------------------ Main App ------------------------
def main_app():
    st.title("🎶 TuneMatch — Your Personalized Music Recommender")

    with st.sidebar:
        uploaded_file = st.file_uploader("Upload CSV dataset", type=["csv"])
        local_path = st.text_input("Or local dataset path", value="")
        n_recommend = st.number_input("Number of recommendations", 1, 20, N_RECOMM_DEFAULT)
        metric = st.selectbox("NN metric", ["cosine","euclidean","manhattan"])
        n_clusters = st.slider("KMeans clusters", 2, 10, 5)

    df = load_dataset(uploaded_file, local_path if local_path.strip() else None)
    st.sidebar.success(f"{len(df):,} tracks loaded")

    X_scaled, scaler = preprocess_features(df, FEATURE_COLUMNS)
    nn = build_index(X_scaled, n_neighbors=n_recommend+1, metric=metric)

    st.subheader("🎯 Pick a song")
    selected_display = st.selectbox("Select a song", df["display_name"].tolist(), index=0)
    query_text = st.text_input("Or search by ID/name")
    if query_text.strip():
        q = query_text.lower()
        idxs = df[df["id"].str.lower()==q].index
        if len(idxs)==0: idxs = df[df["name"].str.lower().str.contains(q)].index
        selected_idx = int(idxs[0]) if len(idxs)>0 else int(df[df["display_name"]==selected_display].index[0])
    else:
        selected_idx = int(df[df["display_name"]==selected_display].index[0])
    selected_row = df.loc[selected_idx]

    # User section
    if st.session_state.get("logged_in"):
        username = st.session_state["username"]
        with st.expander("👤 Profile", expanded=True):
            st.write(f"Logged in as: **{username}**")
            liked_ids = get_liked_songs_ids(username)
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Likes", len(liked_ids))
            c2.metric("Recent 5", len(liked_ids[-5:]))
            c3.metric("Dataset Songs", len(df))
            if liked_ids:
                st.info("🎵 Recent Likes: " + ", ".join(
                    [df[df["id"]==lid]["display_name"].values[0] if not df[df["id"]==lid].empty else lid for lid in liked_ids[-5:]]
                ))
            else:
                st.warning("No liked songs yet.")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("❤️ Like this song"):
                    update_liked_songs_for_user(username, selected_row["id"])
                    st.success("Song liked!")
                    st.rerun()
            with c2:
                if st.button("🗑 Clear liked songs"):
                    clear_liked_songs_for_user(username)
                    st.success("Cleared.")
                    st.rerun()

    # Recommendations
    start = time.time()
    recs, used_method = None, ""
    if st.session_state.get("logged_in"):
        username = st.session_state["username"]
        liked_ids = get_liked_songs_ids(username)
        if liked_ids:
            recs = get_recommendations_from_likes(df, liked_ids, X_scaled, scaler, n_recommend)
            used_method = "based on liked songs"
    if recs is None or recs.empty:
        recs = get_recommendations_nn(df, selected_idx, nn, X_scaled, n_recommend)
        used_method = "based on selected song"
    latency = time.time()-start

    st.subheader(f"🔥 Top {n_recommend} Recommendations ({used_method})")
    st.caption(f"⏱ {latency:.3f}s (metric={metric})")

    for i,row in recs.iterrows():
        st.markdown(
            f"""
            <div class="recommend-card">
                <h4>#{i+1}: {row['name']} — {row['artists_display']}</h4>
                <p>Similarity: <b>{row['similarity']}</b></p>
                <a href="{row['spotify_link']}" target="_blank">🎧 Spotify</a> | 
                <a href="{row['youtube_link']}" target="_blank">📺 YouTube</a>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Visualizations in Tabs
    st.subheader("📊 Visual Insights")
    tab1, tab2 = st.tabs(["Radar Chart", "PCA + KMeans Clusters"])
    with tab1:
        if len(RADAR_FEATURES)>=3:
            radar_fig = build_radar_figure(selected_row, recs, RADAR_FEATURES)
            st.plotly_chart(radar_fig, use_container_width=True)
        else:
            st.info("Radar chart requires at least 3 features.")

    with tab2:
        pca_fig = build_pca_kmeans_figure(X_scaled, df, selected_idx, n_clusters)
        st.plotly_chart(pca_fig, use_container_width=True)

    # Extras: selected song card, dataset preview, logout
    st.markdown("---")
    cols = st.columns([3, 2])
    with cols[0]:
        st.subheader("🎧 Selected Track")
        st.markdown(
            f"""
            <div class="recommend-card">
                <h3>{selected_row['name']}</h3>
                <p><b>Artist(s):</b> {selected_row['artists_display']}</p>
                <p><b>ID:</b> {selected_row['id']}</p>
                <p>
                    <a href="{make_spotify_link(selected_row['name'], selected_row['artists_display'])}" target="_blank">🎧 Spotify search</a>
                    &nbsp;|&nbsp;
                    <a href="{make_youtube_link(selected_row['name'], selected_row['artists_display'])}" target="_blank">📺 YouTube search</a>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with cols[1]:
        st.subheader("🔎 Dataset Preview")
        with st.expander("Show table (first 10 rows)"):
            st.dataframe(df.head(10).loc[:, ["id", "display_name"] + FEATURE_COLUMNS], use_container_width=True)

    # Footer actions
    st.markdown("---")
    fcol1, fcol2, fcol3 = st.columns([1, 2, 1])
    with fcol1:
        if st.button("🔄 Refresh Data"):
            st.experimental_rerun()
    with fcol2:
        st.write("Built with ❤️ — TuneMatch Prototype 2")
    with fcol3:
        if st.session_state.get("logged_in"):
            if st.button("Logout"):
                st.session_state.pop("logged_in", None)
                st.session_state.pop("username", None)
                st.success("Logged out.")
                st.experimental_rerun()

# ------------------------ Entrypoint ------------------------
if __name__ == "__main__":
    # Ensure session_state keys exist to avoid streamlit warnings
    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False
    if "username" not in st.session_state:
        st.session_state["username"] = ""

    if not st.session_state.get("logged_in", False):
        login_page()
    else:
        main_app()