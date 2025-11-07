# 🎵 TuneMatch
Music Recommender
**TuneMatch** is an intelligent music recommendation web app that helps users discover songs matching their unique taste profile.  
Built with **Streamlit**, **SQLite**, and **machine learning**, TuneMatch provides interactive visualizations, personalized recommendations, and a seamless user experience — all within a simple browser interface.

---

## 🚀 Features

- 🎧 **User Authentication** — Sign up and log in with credentials stored securely in an SQLite database.  
- ❤️ **Liked Songs Tracking** — Add or clear your favorite songs, which are persisted between sessions.  
- 🤖 **Smart Recommendations** — Suggests songs based on audio feature similarity (danceability, energy, valence, etc.) using cosine similarity or nearest neighbors.  
- 📊 **Visual Insights** — Displays your music taste profile through radar charts comparing your liked songs against dataset averages.  
- 🔍 **Song Search** — Search for songs by name and explore their detailed audio attributes.  
- 🧠 **Fallback Logic** — Recommends songs intelligently even if no liked songs exist by using a content-based similarity approach.  
- 📈 **Data-Driven** — Uses Spotify dataset features (danceability, loudness, tempo, etc.) for accurate matching.

---

## 🏗️ System Architecture

The system follows a **client–server architecture**:

- **Frontend:** Streamlit web interface (user login, song interaction, visualization)  
- **Backend:** Python-based logic for recommendation generation and database management  
- **Database:** SQLite for lightweight, persistent storage of user credentials and liked songs  
- **Recommendation Engine:** Uses `scikit-learn` and `pandas` to compute similarity scores and suggest top matching tracks  

---

## 🧩 Tech Stack

| Component | Technology |
|------------|-------------|
| **Frontend** | Streamlit |
| **Backend** | Python |
| **Database** | SQLite |
| **ML/Analytics** | scikit-learn, pandas, numpy |
| **Visualizations** | Plotly, Altair |
| **Testing** | pytest, selenium |
| **Code Quality** | flake8, black |

---

## 📸 Visual Overview

- **Radar Chart:** Compares user’s average liked-song features vs dataset averages  
- **Song Table:** Displays recommended songs with key attributes like energy, valence, and tempo  
- **Interactive Controls:** Users can like/unlike songs and instantly refresh recommendations  

---
