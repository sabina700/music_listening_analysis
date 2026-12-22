import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.spotify_utils import load_data, clean_data, add_features

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def bar_plot(series, title, horizontal=False):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    series.plot(kind="barh" if horizontal else "bar", ax=ax, color="#E8A0BF", edgecolor="black")
    if horizontal:
        ax.invert_yaxis()  # biggest value on top
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("")
    st.pyplot(fig)


# ---------- page header ----------
st.set_page_config(page_title="Music Listening Analysis", layout="wide")
st.title("Music Listening Analysis")
st.write("Upload your Spotify **Extended streaming history** files "
         "(`Streaming_History_Audio_*.json`) or a CSV with the same columns.")
st.caption("Your files are processed in memory only and are never saved.")

files = st.file_uploader("Upload files", type=["json", "csv"], accept_multiple_files=True)
timezone = st.selectbox("Your time zone", ["UTC", "Europe/Bucharest", "Europe/London", "America/New_York"])

if not files:
    st.info("Upload at least one file to start.")
    st.stop()

# ---------- loading and cleaning the data  ----------
try:
    df = add_features(clean_data(load_data(files), timezone=timezone))
except ValueError as error:
    st.error(str(error))
    st.stop()

# ---------- overview ----------
col1, col2, col3 = st.columns(3)
col1.metric("Songs played", f"{len(df):,}")
col2.metric("Hours listened", f"{df['mins_played'].sum() / 60:,.0f}")
col3.metric("Skip rate", f"{df['skipped'].mean() * 100:.1f}%")

# ---------- time of listening ----------
st.subheader("When do you listen?")
left, right = st.columns(2)
with left:
    bar_plot(df.groupby("hour")["mins_played"].sum() / 60, "Hours listened by hour of the day")
with right:
    bar_plot(df.groupby("weekday")["mins_played"].sum().reindex(DAYS) / 60, "Hours listened by day of the week")

# ---------- top artists ----------
st.subheader("Your top artists")
top_artists = df.groupby("artist_name")["mins_played"].sum().sort_values(ascending=False).head(10) / 60
bar_plot(top_artists, "Top 10 artists (hours)", horizontal=True)

# ---------- skip prediction ----------
st.subheader("Can we predict when you skip a song?")
if len(df) < 1000 or df["skipped"].sum() < 50:
    st.warning("Not enough data (or too few skips) to train a reliable model.")
else:
    features = ["hour", "is_weekend", "shuffle", "platform", "reason_start"]
    X = pd.get_dummies(df[features], columns=["platform", "reason_start"])
    y = df["skipped"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    tree = DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42)
    tree.fit(X_train, y_train)
    auc = roc_auc_score(y_test, tree.predict_proba(X_test)[:, 1])

    st.metric("Model quality (AUC)", f"{auc:.2f}")
    st.caption("0.5 = random guess, 1.0 = perfect prediction.")
    importance = pd.Series(tree.feature_importances_, index=X.columns).sort_values(ascending=False).head(8)
    bar_plot(importance, "What matters most for skipping", horizontal=True)