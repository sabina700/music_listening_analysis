# music_listening_analysis

Analysis of a Spotify listening history (about 150,000 plays, 2013–2024) using Python.
The project covers data cleaning, exploration, a few statistical tests, a model that tries
to predict skipped songs, and a small Streamlit app that works with anyone's Spotify export.

The data is a public Spotify streaming history from Kaggle. The code is written so it also
works on a real Spotify export.

![App](images/app.png)

## Steps

1. Cleaning: timestamps converted to dates, rows with missing values and duplicates removed
   (149,860 rows at the start, 148,463 after cleaning).
2. Exploration: listening time by hour, day of the week and month, top artists.
3. Statistics: chi-square and Mann-Whitney tests.
4. Model: logistic regression and a decision tree for predicting skipped songs.
5. App: Streamlit page where users upload their own files.

## Results

Skips depend on the time of day. Around 1–2 AM and 7–8 AM about 9% of songs are skipped,
while around midday the rate drops under 2%.

With shuffle on, 5.5% of songs are skipped, compared to 4.2% without shuffle,
probably because the user doesn't choose the next song.

Listening time is lower on weekends: a median of 70 minutes a day, compared to 89 on weekdays.

All three differences are statistically significant (p < 0.001).

## Skip model

Only about 5% of plays are skipped, so accuracy is not a useful measure here: a model that
always predicts "not skipped" would reach 95% without learning anything. The models were
trained with balanced class weights and compared using AUC.

`reason_end` and `ms_played` were not used as features, since they already reveal whether
a song was skipped.

| Model | AUC | Recall (skip) | Precision (skip) |
|---|---|---|---|
| Logistic regression | 0.71 | 0.80 | 0.09 |
| Decision tree | 0.72 | 0.66 | 0.10 |

The results are modest: hour, shuffle and platform say little about a specific song.
When the model predicts a skip, though, the chance of an actual skip is close to double
the 5% baseline.

## How to run

```
git clone https://github.com/sabina700/music_listening_analysis.git
cd music_listening_analysis
pip install -r requirements.txt
streamlit run app.py
```

The app accepts Spotify's Extended streaming history files (`Streaming_History_Audio_*.json`)
or a CSV with the same columns. Uploaded files are processed in memory and not saved.

## Files

- `notebooks/` – cleaning, exploration, statistics and model, in this order
- `src/spotify_utils.py` – loading and cleaning functions used by the app
- `app.py` – Streamlit app

## Limitations

The data comes from a single user, so the results describe one person's habits.
Timestamps are in UTC, so the hours may differ from the user's local time.