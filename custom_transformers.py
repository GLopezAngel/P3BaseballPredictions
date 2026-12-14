"""
Contains custom transformer classes and functions to be imported into preparation and training notebooks.

Two kinds of code live here:

* Functions that build columns from the pitch-by-pitch data (load_pitches, build_features). They only
  rearrange past events, so nothing is "learned" from the data and they are safe to run before
  cross-validation.
* Scikit-learn transformers (SituationFeatures, Clipper, ShrunkRate). ShrunkRate learns a number from the
  training data, so it has to be inside the pipeline, where each cross-validation fold fits its own copy.
"""

import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted

# Identifies one plate appearance: the game, the at-bat within the game, and the pitcher
PA_KEY = ["game_pk", "at_bat_number", "pitcher"]

# How each plate appearance result counts (same definitions as the framing notebook)
ON_BASE = {"single", "double", "triple", "home_run", "walk", "hit_by_pitch"}
DROPPED = {"intent_walk", "sac_bunt", "sac_bunt_double_play", "catcher_interf", "truncated_pa"}

# Pitch descriptions used to find swings and misses
MISSES = ["swinging_strike", "swinging_strike_blocked", "foul_tip"]
SWINGS = MISSES + ["foul", "hit_into_play"]


# ---- Loading -----------------------------------------------------------------------------------------

def plain_numbers(df):
    """Convert pybaseball's nullable number types to regular ints (IDs) and floats (everything else)."""
    ids = {"game_pk", "at_bat_number", "pitch_number", "pitcher", "batter"}
    for c in df.columns:
        if str(df[c].dtype) in ("Int64", "Float64"):
            df[c] = df[c].astype("int64" if c in ids else "float64")
    return df


# The only Statcast columns the pitch-based features need
PITCH_COLUMNS = ["game_pk", "game_date", "at_bat_number", "pitch_number", "pitcher", "batter", "events",
                 "description", "type", "estimated_ba_using_speedangle"]


def save_trimmed_pitches(season, folder="data_cache"):
    """
    Save a small copy of one season's Statcast file with only PITCH_COLUMNS (about 2.5 MB instead of 100 MB).

    The full downloads are too big for GitHub, so the repo keeps these copies instead. Every row is kept;
    only unused columns are left out, so the features built from them are exactly the same.
    """
    pitches = pd.read_parquet(f"{folder}/statcast_{season}.parquet", columns=PITCH_COLUMNS)
    pitches["game_date"] = pd.to_datetime(pitches["game_date"])
    path = f"{folder}/pitches_{season}.parquet"
    pitches.to_parquet(path, index=False)
    return path


def load_pitches(last_day, seasons=(2025, 2026), folder="data_cache"):
    """
    Load every pitch thrown on or before last_day, in the order they were thrown.

    Later pitches are filtered out while the file is being read, so asking for the training period
    never brings the test period into memory. Reads the trimmed copies (pitches_<season>.parquet),
    making them from the full Statcast downloads the first time if they are missing.
    """
    last_day = pd.Timestamp(last_day)
    cols = PITCH_COLUMNS
    parts = []
    for season in seasons:
        path = f"{folder}/pitches_{season}.parquet"
        if not os.path.exists(path):
            save_trimmed_pitches(season, folder)
        # Some pandas versions save the date as text, others as a real date
        is_text = "string" in str(pq.read_schema(path).field("game_date").type)
        cutoff = f"{last_day:%Y-%m-%d}" if is_text else last_day
        part = pd.read_parquet(path, columns=cols, filters=[("game_date", "<=", cutoff)])
        part["game_date"] = pd.to_datetime(part["game_date"])
        parts.append(plain_numbers(part))
    pitches = pd.concat(parts, ignore_index=True)
    pitches = pitches.drop_duplicates(["game_pk", "at_bat_number", "pitch_number"])
    return pitches.sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)


# ---- Building features from pitches ------------------------------------------------------------------

def recent_average(pitches, values, window, at_least):
    """
    For every pitch, the average of the pitcher's last `window` usable values in this game.

    Missing values are skipped. The result is shifted by one pitch so a pitch never sees itself, and it
    is missing until there are `at_least` values to average.
    """
    start = [pitches["game_pk"], pitches["pitcher"]]
    v = values.dropna()
    groups = v.groupby([pitches["game_pk"].loc[v.index], pitches["pitcher"].loc[v.index]])
    average = groups.rolling(window, min_periods=at_least).mean()
    average = average.reset_index(level=[0, 1], drop=True).reindex(pitches.index)
    return average.groupby(start).ffill().groupby(start).shift(1)


def add_recent_form(pa, pitches):
    """
    Add what the pitcher has been doing lately in this game, read at the first pitch to each batter:
    recent_ball_rate (last 15 pitches) and recent_whiff_rate (last 12 swings).
    """
    swing = pitches["description"].isin(SWINGS)
    form = pitches[PA_KEY].assign(
        recent_ball_rate=recent_average(pitches, (pitches["type"] == "B").astype(float), 15, 10),
        recent_whiff_rate=recent_average(
            pitches, pitches["description"].isin(MISSES).astype(float).where(swing), 12, 6),
    ).drop_duplicates(PA_KEY)          # the first pitch of each plate appearance
    return pa.merge(form, on=PA_KEY, how="left", validate="one_to_one")


def finished_plate_appearances(pitches):
    """
    One row per finished plate appearance, with two ways to score it:

    ob  = 1 if the batter reached base, 0 if not (what actually happened)
    xob = the same, except a ball in play scores Statcast's estimated chance of a hit based on how hard
          and at what angle it was hit. It removes some luck: a line drive that gets caught still counts
          as a good swing.
    """
    last = pitches.dropna(subset=["events"]).groupby(["game_pk", "at_bat_number"]).tail(1)
    last = last[~last["events"].isin(DROPPED)].copy()
    last["ob"] = last["events"].isin(ON_BASE).astype(float)
    walked = last["events"].isin(["walk", "hit_by_pitch"])
    struck_out = last["events"].str.startswith("strikeout")
    # About 1.5% of balls in play have no estimate, so those use the actual result
    in_play = last["estimated_ba_using_speedangle"].fillna(last["ob"])
    last["xob"] = np.select([walked, struck_out], [1.0, 0.0], default=in_play)
    return last


def add_player_history(pa, pitches):
    """
    Add each batter's and pitcher's totals from EARLIER DATES only: plate appearances, times reached base
    (ob) and expected times reached base (xob). Today's game is never counted, even in a doubleheader.

    These are left as totals because turning them into a rate means deciding how much to trust a small
    sample. ShrunkRate makes that decision inside the pipeline, where it can be tuned.
    """
    finished = finished_plate_appearances(pitches)
    pa = pa.copy()
    pa["game_date"] = pd.to_datetime(pa["game_date"]).astype("datetime64[ns]")
    pa["_row"] = np.arange(len(pa))
    for who in ("batter", "pitcher"):
        names = {"ob_total": f"{who}_ob_total", "xob_total": f"{who}_xob_total", "pa_total": f"{who}_pa_total"}
        daily = finished.groupby([who, "game_date"]).agg(
            ob_total=("ob", "sum"), xob_total=("xob", "sum"), pa_total=("ob", "size")).reset_index()
        daily["game_date"] = daily["game_date"].astype("datetime64[ns]")
        daily = daily.sort_values("game_date")
        running = daily.groupby(who)[list(names)].cumsum()
        totals = pd.concat([daily[[who, "game_date"]], running], axis=1).rename(columns=names)
        # Most recent total from before today (allow_exact_matches=False leaves out today itself)
        pa = pd.merge_asof(pa.sort_values("game_date"), totals, on="game_date", by=who,
                           direction="backward", allow_exact_matches=False)
        pa[list(names.values())] = pa[list(names.values())].fillna(0)      # no history yet
    return pa.sort_values("_row").drop(columns="_row").reset_index(drop=True)


def build_features(pa, pitches):
    """Take a saved train or test set plus the pitches, and add every column the pipeline needs."""
    rows = len(pa)
    pa = plain_numbers(pa.copy())
    # One high-altitude ballpark (Mexico City) is missing its elevation in the MLB data
    mexico_city = pa["venue_name"].eq("Estadio Alfredo Harp Helu")
    pa["venue_elevation"] = pa["venue_elevation"].mask(mexico_city, 7350)

    pa = add_recent_form(pa, pitches)
    pa = add_player_history(pa, pitches)
    assert len(pa) == rows, "a merge added or dropped rows"
    return pa.sort_values(["game_date", "game_pk", "at_bat_number"]).reset_index(drop=True)


# ---- Cross-validation --------------------------------------------------------------------------------

def date_folds(dates, n_folds=5, first_train=1 / 3):
    """
    Cross-validation folds that always train on earlier games and validate on later ones.

    The first `first_train` of the plate appearances is only ever trained on. The rest is cut into n_folds
    blocks of about the same size, always between two days so no game is split. Returns a list of
    (train rows, validation rows), which can be passed as `cv=` to any scikit-learn function.
    """
    dates = pd.Series(pd.to_datetime(np.asarray(dates)))
    share = dates.value_counts().sort_index().cumsum() / len(dates)
    edges = [share[share > s].index[0] for s in np.linspace(first_train, 1, n_folds + 1)[:-1]]
    edges.append(dates.max() + pd.Timedelta(days=1))
    return [(np.flatnonzero(dates < a), np.flatnonzero((dates >= a) & (dates < b)))
            for a, b in zip(edges, edges[1:])]


# ---- Transformers ------------------------------------------------------------------------------------

class SituationFeatures(BaseEstimator, TransformerMixin):
    """
    Adds simple columns that come from combining or simplifying other columns in the same row:

    lineup_spot      1-9, where the batter is in the order
    same_hand        1 if the batter bats from the same side the pitcher throws from
    pitcher_home     1 if the pitcher's team is at home
    any_runner       1 if there is at least one runner on base
    early_il_return  1 if this is one of the starter's first `il_starts` starts after the injured list
    high_altitude    1 if the ballpark is above `altitude` feet (Denver and Mexico City)
    """
    new_columns = ["lineup_spot", "same_hand", "pitcher_home", "any_runner", "early_il_return", "high_altitude"]

    def __init__(self, il_starts=3, altitude=4000):
        self.il_starts = il_starts
        self.altitude = altitude

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        X = X[self.feature_names_in_]          # ignore columns that weren't there in fit (like the target)
        return X.assign(
            lineup_spot=(X["batter_num"] - 1) % 9 + 1,
            same_hand=(X["stand"] == X["p_throws"]).astype(int),
            pitcher_home=(X["fielding_team"] == X["home_team"]).astype(int),
            any_runner=(X["runners_on"] > 0).astype(int),
            # A missing value is never <= or >, so "not on the injured list" and "unknown" become 0
            early_il_return=(X["starts_since_il_return"] <= self.il_starts).astype(int),
            high_altitude=(X["venue_elevation"] > self.altitude).astype(int),
        )

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return np.append(self.feature_names_in_, self.new_columns).astype(object)


class Clipper(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Caps values at `low` and `high`, so a sensor error or a rare blowout can't pull the model around."""

    def __init__(self, low, high):
        self.low = low
        self.high = high

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return X.clip(self.low, self.high)


class ShrunkRate(BaseEstimator, TransformerMixin):
    """
    Turns two columns, [total, number of plate appearances], into one rate that small samples can't distort.

    Every player starts with `weight` plate appearances at the league-average rate, and real plate appearances
    are added on top. Someone with no history gets exactly the league average, and someone with thousands gets
    almost exactly their own rate. The league average is learned from the training labels in fit().
    """

    def __init__(self, weight=200, name="rate"):
        self.weight = weight
        self.name = name

    def fit(self, X, y):
        self.league_rate_ = float(np.mean(y))
        return self

    def transform(self, X):
        check_is_fitted(self, "league_rate_")
        total, n = X.iloc[:, 0], X.iloc[:, 1]
        rate = (total + self.weight * self.league_rate_) / (n + self.weight)
        return rate.to_frame(self.name)

    def get_feature_names_out(self, input_features=None):
        return np.array([self.name], dtype=object)
