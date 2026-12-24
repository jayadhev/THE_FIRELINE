"""Separate Phase 10 advanced, target-specific experiments.

This script never overwrites preserved artifacts or reads blind labels.
"""

from __future__ import annotations

import os
import time

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import (
    ExtraTreesClassifier, HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from modules.ai_model import (
    PHASE10_FEATURE_COLUMNS, clear_feature_cache,
    extract_checkpoint_features,
)


PROJECT = os.path.dirname(__file__)
DATA = os.path.join(PROJECT, "FIRELINE_dataset_bundle (3)", "data")
TARGETS = ("burning_now", "affected_now", "new_affected_3", "new_affected_6")
MODELS = ("random_forest", "extra_trees", "hist_gradient_boosting")


def clean_thermal(table):
    table = table.copy()
    value = pd.to_numeric(table["thermal_value"], errors="coerce")
    units = table["thermal_unit"].astype(str).str.lower()
    normalized = value.copy()
    pct = units.str.contains("pct")
    fraction = units.str.contains("fraction")
    normalized[pct] = value[pct] / 100.0
    normalized[~(pct | fraction)] = np.nan
    normalized[(pct & ((value < 0) | (value > 100)))] = np.nan
    normalized[(fraction & ((value < 0) | (value > 1)))] = np.nan
    table["thermal_value"] = normalized
    table["quality_hint"] = pd.to_numeric(
        table["quality_hint"], errors="coerce").clip(0, 1).fillna(0.5)
    table = table[(table.available_step <= table.cutoff) &
                  (table.event_step <= table.cutoff)]
    return table


def normalize_weather_packets(packets):
    packets = packets.copy()
    speed = pd.to_numeric(packets["wind_speed"], errors="coerce")
    units = packets["speed_unit"].astype(str).str.lower()
    mps = speed.copy()
    mps[units.str.contains("km")] = speed[units.str.contains("km")] / 3.6
    known_units = units.str.contains(r"(?:km|m/s|m_per_s)", regex=True)
    mps[~known_units & units.notna()] = np.nan
    mps[(mps < 0) | (mps > 60)] = np.nan
    packets["wind_speed_mps"] = mps

    direction = pd.to_numeric(packets["wind_from_deg"], errors="coerce")
    packets["wind_from_deg"] = direction.where(direction.between(0, 360), np.nan)
    packets["temp_c"] = pd.to_numeric(packets["temp_c"], errors="coerce").where(
        pd.to_numeric(packets["temp_c"], errors="coerce").between(-50, 60), np.nan)
    packets["humidity_pct"] = pd.to_numeric(
        packets["humidity_pct"], errors="coerce").where(
        pd.to_numeric(packets["humidity_pct"], errors="coerce").between(0, 100),
        np.nan)
    return packets


def nearest_weather(packets, terrain, cutoff, scenario):
    packets = packets[
        (packets["scenario_id"] == scenario)
        & (pd.to_numeric(packets["available_step"], errors="coerce") <= cutoff)
        & (pd.to_numeric(packets["event_step"], errors="coerce") <= cutoff)
    ].copy()
    packets = normalize_weather_packets(packets)
    packets = packets.sort_values(
        ["station_id", "event_step", "available_step"]).groupby(
        "station_id", as_index=False).tail(1)
    terrain_index = terrain.drop_duplicates("cell_id").set_index("cell_id")
    stations = packets[
        packets[["x_m", "y_m", "wind_speed_mps", "wind_from_deg",
                 "temp_c", "humidity_pct"]].notna().any(axis=1)]
    sx = pd.to_numeric(stations["x_m"], errors="coerce").to_numpy(float)
    sy = pd.to_numeric(stations["y_m"], errors="coerce").to_numpy(float)
    cells = terrain_index.index
    out = pd.DataFrame(index=cells)
    out["wind_speed"] = np.nan
    out["wind_toward"] = np.nan
    out["temperature"] = np.nan
    out["humidity"] = np.nan
    if not len(stations):
        out["missing_weather"] = 1.0
        return out
    xy = terrain_index[["x_m", "y_m"]].to_numpy(float)
    finite = np.isfinite(sx) & np.isfinite(sy)
    sx, sy = sx[finite], sy[finite]
    stations = stations.iloc[np.flatnonzero(finite)]
    if not len(stations):
        out["missing_weather"] = 1.0
        return out
    distances = ((xy[:, None, 0] - sx[None, :]) ** 2
                 + (xy[:, None, 1] - sy[None, :]) ** 2)
    nearest = np.argmin(distances, axis=1)
    out["wind_speed"] = stations["wind_speed_mps"].to_numpy(float)[nearest]
    out["wind_toward"] = stations["wind_from_deg"].to_numpy(float)[nearest]
    out["temperature"] = stations["temp_c"].to_numpy(float)[nearest]
    out["humidity"] = stations["humidity_pct"].to_numpy(float)[nearest]
    out["missing_weather"] = (~out.notna().all(axis=1)).astype(float)
    return out


def thermal_groups(packets, scenario, cutoff):
    packets = packets[
        (packets["scenario_id"] == scenario)
        & (pd.to_numeric(packets["available_step"], errors="coerce") <= cutoff)
        & (pd.to_numeric(packets["event_step"], errors="coerce") <= cutoff)
    ].copy()
    packets["cutoff"] = cutoff
    packets = clean_thermal(packets)
    return packets


def build_frame(cutoff, truth, terrain, thermal_packets, weather_packets, historical):
    clear_feature_cache()
    features = extract_checkpoint_features(
        "CAL01", cutoff, terrain, thermal_packets, weather_packets,
        historical_transitions=historical)
    weather = nearest_weather(weather_packets, terrain, cutoff, "CAL01")
    features = features.set_index("cell_id")
    for column in ("wind_speed", "wind_toward", "temperature", "humidity",
                   "missing_weather"):
        if column == "missing_weather":
            continue
        features[column] = weather[column].reindex(features.index)
    features["missing_weather"] = weather["missing_weather"].reindex(features.index)

    thermal = thermal_groups(thermal_packets, "CAL01", cutoff)
    values = {}
    for cell, group in thermal.groupby("cell_id"):
        values_valid = group["thermal_value"].dropna()
        if values_valid.empty:
            values[cell] = (np.nan, np.nan, 0, np.nan)
            continue
        weights = group.loc[values_valid.index, "quality_hint"].to_numpy(float)
        weighted = (float(np.average(values_valid.to_numpy(float), weights=weights))
                    if weights.sum() else float(values_valid.mean()))
        values[cell] = (
            float(values_valid.mean()), weighted, len(values_valid),
            float(values_valid.max() - values_valid.min()))
    for column, index in (
        ("thermal_mean", 0), ("thermal_weighted", 1),
        ("thermal_count", 2), ("thermal_spread", 3)):
        features[column] = pd.Series(
            {cell: data[index] for cell, data in values.items()},
            index=features.index)
    features["missing_thermal"] = (~features["thermal_count"].fillna(0).gt(0)).astype(float)

    thermal_grid = np.zeros((64, 64))
    for cell, value in features["thermal_weighted"].items():
        rc = (int(cell[1:]) // 64, int(cell[1:]) % 64)
        if np.isfinite(value):
            thermal_grid[rc] = value
    active = thermal_grid >= 0.55
    active_rows, active_cols = np.where(active)
    active_neighbor = np.zeros((64, 64))
    local_intensity = np.zeros((64, 64))
    distance = np.full((64, 64), np.nan)
    for r in range(64):
        for c in range(64):
            neighbors = thermal_grid[max(0,r-1):r+2, max(0,c-1):c+2]
            active_neighbor[r,c] = np.sum(neighbors >= 0.55)
            local_intensity[r,c] = np.nanmean(neighbors)
            if len(active_rows):
                distance[r,c] = 100 * np.min(np.hypot(active_rows-r, active_cols-c))
    features["active_neighbor_count"] = [
        active_neighbor[int(cell[1:])//64, int(cell[1:])%64]
        for cell in features.index]
    features["high_thermal_neighbor_count"] = features["active_neighbor_count"]
    features["local_thermal_intensity"] = [
        local_intensity[int(cell[1:])//64, int(cell[1:])%64]
        for cell in features.index]
    features["distance_to_thermal_m"] = [
        distance[int(cell[1:])//64, int(cell[1:])%64]
        for cell in features.index]

    labels = truth[(truth.scenario_id == "CAL01") &
                   (truth.cutoff_step == cutoff)][[
        "cell_id", "burning_now", "affected_now",
        "new_affected_3", "new_affected_6"]]
    frame = features.reset_index().merge(
        labels, on="cell_id", how="inner", validate="one_to_one")
    frame["scenario_id"] = "CAL01"
    frame["cutoff_step"] = cutoff
    assert len(frame) == 4096 and frame.cell_id.is_unique
    return frame


def make_model(name, random_state=42):
    if name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=300, max_depth=16, min_samples_leaf=3,
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=random_state)
    elif name == "extra_trees":
        model = ExtraTreesClassifier(
            n_estimators=300, max_depth=16, min_samples_leaf=3,
            class_weight="balanced", n_jobs=-1, random_state=random_state)
    elif name == "hist_gradient_boosting":
        model = HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=31,
            l2_regularization=2.0, random_state=random_state)
    else:
        raise ValueError(name)
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", model)])


def positive_probability(model, frame, columns):
    probabilities = model.predict_proba(frame[columns])
    classes = list(model.named_steps["model"].classes_)
    return probabilities[:, classes.index(1)]


def sigmoid_calibrate(raw, labels):
    calibrator = LogisticRegression(max_iter=1000)
    calibrator.fit(np.asarray(raw).reshape(-1, 1), labels)
    return calibrator


def calibrated(calibrator, raw):
    return calibrator.predict_proba(np.asarray(raw).reshape(-1, 1))[:, 1]


def f2_threshold(labels, probability):
    precision, recall, thresholds = precision_recall_curve(labels, probability)
    if not len(thresholds):
        return 0.5
    precision, recall = precision[:-1], recall[:-1]
    f2 = np.divide(5*precision*recall, 4*precision+recall,
                   out=np.zeros_like(precision),
                   where=(4*precision+recall)>0)
    return float(thresholds[int(np.argmax(f2))])


def metrics(labels, probability, threshold):
    predicted = (probability >= threshold).astype(int)
    cm = confusion_matrix(labels, predicted, labels=[0, 1])
    precision = precision_score(labels, predicted, zero_division=0)
    recall = recall_score(labels, predicted, zero_division=0)
    f1 = f1_score(labels, predicted, zero_division=0)
    f2 = 5*precision*recall/(4*precision+recall) if 4*precision+recall else 0
    return {
        "precision": float(precision), "recall": float(recall),
        "f1": float(f1), "f2": float(f2),
        "roc_auc": float(roc_auc_score(labels, probability)),
        "pr_auc": float(average_precision_score(labels, probability)),
        "brier": float(brier_score_loss(labels, probability)),
        "confusion_matrix": cm.tolist(),
        "false_positive_count": int(cm[0,1]),
        "false_negative_count": int(cm[1,0]),
    }


def run(output="phase10_advanced.joblib"):
    terrain = pd.read_csv(os.path.join(DATA, "terrain.csv"))
    thermal = pd.read_csv(os.path.join(DATA, "thermal_packets.csv"))
    weather = pd.read_csv(os.path.join(DATA, "weather_packets.csv"))
    historical = pd.read_csv(os.path.join(DATA, "historical_transitions.csv"))
    truth = pd.read_csv(os.path.join(DATA, "calibration_truth.csv"))
    truth = truth[truth.scenario_id == "CAL01"]

    started = time.perf_counter()
    frames = {cutoff: build_frame(
        cutoff, truth, terrain, thermal, weather, historical)
        for cutoff in (18, 30, 42, 54, 66)}
    feature_time = time.perf_counter() - started
    train = pd.concat([frames[18], frames[30]], ignore_index=True)
    calibration = frames[42]
    holdouts = {54: frames[54], 66: frames[66]}

    # Use the scientifically available Phase 10 columns; extra corrected fields
    # are added to the base feature list.
    columns = list(PHASE10_FEATURE_COLUMNS)
    for column in ("thermal_packet_age", "thermal_change", "weather_change",
                   "missing_thermal", "missing_weather", "active_neighbor_count",
                   "high_thermal_neighbor_count", "local_thermal_intensity",
                   "distance_to_thermal_m", "terrain_aspect_deg"):
        if column not in columns:
            columns.append(column)

    results = {}
    training_models = {}
    training_time = 0
    for target in TARGETS:
        results[target] = {}
        for model_name in MODELS:
            model = make_model(model_name)
            y_train = train[target].astype(int)
            started = time.perf_counter()
            if model_name == "hist_gradient_boosting":
                positive = y_train.mean()
                weights = np.where(y_train == 1,
                                   1 / max(positive, 1e-6),
                                   1 / max(1-positive, 1e-6))
                model.fit(train[columns], y_train,
                          model__sample_weight=weights)
            else:
                model.fit(train[columns], y_train)
            training_time += time.perf_counter() - started

            raw_cal = positive_probability(model, calibration, columns)
            y_cal = calibration[target].to_numpy(int)
            calibrator = sigmoid_calibrate(raw_cal, y_cal)
            cal_prob = calibrated(calibrator, raw_cal)
            threshold = f2_threshold(y_cal, cal_prob)
            key = (target, model_name)
            training_models[key] = (model, calibrator, threshold)
            results[target][model_name] = {"threshold": threshold,
                                           "checkpoints": {}}
            for cutoff, frame in holdouts.items():
                probability = calibrated(
                    calibrator, positive_probability(model, frame, columns))
                results[target][model_name]["checkpoints"][cutoff] = metrics(
                    frame[target].to_numpy(int), probability, threshold)

    artifact_path = os.path.join(PROJECT, output)
    joblib.dump({
        "results": results,
        "models": {key: value[0] for key, value in training_models.items()},
        "calibrators": {key: value[1] for key, value in training_models.items()},
        "thresholds": {key: value[2] for key, value in training_models.items()},
        "feature_columns": columns,
        "train_cutoffs": [18,30],
        "calibration_cutoffs": [42],
        "holdout_cutoffs": [54,66],
    }, artifact_path)
    print("feature_generation_seconds", feature_time)
    print("training_seconds", training_time)
    print("peak_rss_mb", psutil.Process().memory_info().rss/1048576)
    print("artifact_bytes", os.path.getsize(artifact_path))
    print(results)


if __name__ == "__main__":
    run()
