import pandas as pd
RENAME_COLUMNS={
    "master_metadata_track_name":"track_name",
    "master_metadata_album_artist_name":"artist_name",
    "master_metadata_album_album_name":"album_name",
}
COLUMNS=["ts","platform","ms_played","track_name","artist_name","album_name","reason_start","reason_end","shuffle","skipped"]

def load_data(files):
    if not isinstance(files,list):
        files=[files]

    frames= []
    for f in files:
        name=getattr(f,"name",str(f)) #for file paths and uploaded files
        if name.endswith(".json"):
            frames.append(pd.read_json(f)) #the official spotify report is in .json format
        else:
            frames.append(pd.read_csv(f))

    df=pd.concat(frames,ignore_index=True).rename(columns=RENAME_COLUMNS)

    missing =[c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Verify that it is a Spotify streaming history file.")
    return df[COLUMNS]

#removing missing values , fixing types, dropping duplicates
def clean_data(df,timezone=None): 
    df=df.copy()
    df=df.dropna(subset=["track_name","reason_start","reason_end"])
    df["skipped"]=df["skipped"].fillna(False).astype(bool)
    df["ts"]=pd.to_datetime(df["ts"],utc=True)
    if timezone:
        df["ts"]=df["ts"].dt.tz_convert(timezone)
    return df.drop_duplicates()
    
def add_features(df):
    df = df.copy()
    df["mins_played"] = df["ms_played"] / 60000
    df["hour"] = df["ts"].dt.hour
    df["weekday"] = df["ts"].dt.day_name()
    df["year"] = df["ts"].dt.year
    df["is_weekend"] = df["ts"].dt.dayofweek >= 5
    return df
    