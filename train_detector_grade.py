"""
Training script for detector grade prediction using sequence modeling with
bidirectional LSTMs, masking-aware self-attention, and validation monitoring.
"""

import argparse
import os
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import (
    BatchNormalization,
    Bidirectional,
    Dense,
    Dropout,
    Input,
    LSTM,
    MultiHeadAttention,
    Add,
    Lambda,
)
from tensorflow.keras.losses import Huber
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


def load_and_preprocess(file_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load the dataset, clean it, and return padded sequences with targets."""
    data = pd.read_csv(file_path)

    # Convert non-numeric columns except SheetName
    for col in data.columns:
        if data[col].dtype == "object" and col != "SheetName":
            print(f"Warning: Converting non-numeric column {col} to numeric.")
            data[col] = pd.to_numeric(data[col], errors="coerce")

    data.dropna(inplace=True)
    data = data.sort_values(by="SheetName", ascending=True).reset_index(drop=True)

    grouped_data: List[np.ndarray] = []
    targets: List[float] = []
    grouped_sheets: List[str] = []

    for sheet_name, group in data.groupby("SheetName"):
        group_features = group.drop(columns=["SheetName", "Detector grade portion (%)"], errors="ignore")

        if group_features.empty:
            print(f"Skipping {sheet_name}: no feature columns available.")
            continue

        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(group_features)

        # Aggregate target for the sequence
        if "Detector grade portion (%)" not in group.columns:
            print(f"Skipping {sheet_name}: target column missing.")
            continue

        target_value = group["Detector grade portion (%)"].max()

        # Filter corrupted targets
        if target_value >= 100:
            print(f"Skipping {sheet_name}: target {target_value} outside expected range (< 100).")
            continue

        grouped_data.append(features_scaled)
        targets.append(float(target_value))
        grouped_sheets.append(sheet_name)

    if not grouped_data:
        raise ValueError("No valid sequences found after preprocessing.")

    X_list = np.array(grouped_data, dtype=object)
    y_array = np.array(targets, dtype=np.float32)

    max_sequence_length = max(seq.shape[0] for seq in X_list)
    feature_dim = X_list[0].shape[1]

    X_padded = tf.keras.preprocessing.sequence.pad_sequences(
        X_list,
        maxlen=max_sequence_length,
        padding="post",
        dtype="float32",
        value=0.0,
    )

    return X_padded, y_array, grouped_sheets


def build_model(max_sequence_length: int, feature_dim: int) -> Model:
    """Build a masking-aware LSTM model with self-attention."""
    input_layer = Input(shape=(max_sequence_length, feature_dim))

    # Derive a mask from padded zeros
    sequence_mask = Lambda(lambda x: tf.reduce_any(tf.not_equal(x, 0.0), axis=-1), name="sequence_mask")(input_layer)
    attention_mask = Lambda(lambda m: tf.cast(m, tf.bool), name="attention_mask")(sequence_mask)

    lstm_1 = Bidirectional(
        LSTM(
            256,
            return_sequences=True,
            kernel_regularizer=tf.keras.regularizers.l2(1e-4),
            dropout=0.2,
            recurrent_dropout=0.1,
        ),
        name="bilstm_1",
    )(input_layer, mask=attention_mask)

    lstm_2 = Bidirectional(
        LSTM(
            128,
            return_sequences=True,
            kernel_regularizer=tf.keras.regularizers.l2(1e-4),
            dropout=0.2,
            recurrent_dropout=0.1,
        ),
        name="bilstm_2",
    )(lstm_1, mask=attention_mask)

    lstm_3 = Bidirectional(
        LSTM(
            64,
            return_sequences=True,
            kernel_regularizer=tf.keras.regularizers.l2(1e-4),
            dropout=0.2,
            recurrent_dropout=0.1,
        ),
        name="bilstm_3",
    )(lstm_2, mask=attention_mask)

    attention_output = MultiHeadAttention(num_heads=4, key_dim=64, name="self_attention")(
        lstm_3, lstm_3, attention_mask=attention_mask
    )
    residual = Add(name="attention_residual")([attention_output, lstm_3])
    norm = BatchNormalization(name="post_attention_norm")(residual)

    lstm_4 = Bidirectional(
        LSTM(
            64,
            return_sequences=False,
            kernel_regularizer=tf.keras.regularizers.l2(1e-4),
            dropout=0.2,
            recurrent_dropout=0.1,
        ),
        name="bilstm_4",
    )(norm, mask=attention_mask)

    dense_1 = Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4), name="dense_1")(lstm_4)
    dropout_1 = Dropout(0.2, name="dropout_1")(dense_1)

    dense_2 = Dense(128, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4), name="dense_2")(dropout_1)
    dropout_2 = Dropout(0.2, name="dropout_2")(dense_2)

    dense_3 = Dense(64, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4), name="dense_3")(dropout_2)
    dropout_3 = Dropout(0.2, name="dropout_3")(dense_3)

    output_layer = Dense(1, activation="linear", name="output")(dropout_3)

    model = Model(inputs=input_layer, outputs=output_layer, name="detector_grade_predictor")

    optimizer = Adam(learning_rate=0.001, clipnorm=1.0, epsilon=1e-7)
    model.compile(optimizer=optimizer, loss=Huber(delta=1.0), metrics=["mae"])

    return model


def train_model(X: np.ndarray, y: np.ndarray, model_dir: str = "models") -> Model:
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "detector_grade_best.keras")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )

    model = build_model(max_sequence_length=X.shape[1], feature_dim=X.shape[2])

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=50, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=15, min_lr=1e-5, verbose=1),
        ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True, verbose=1),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=500,
        batch_size=32,
        callbacks=callbacks,
        verbose=1,
    )

    plot_history(history)
    return model


def plot_history(history: tf.keras.callbacks.History) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Huber Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.show()


def predict_and_sort(model: Model, X_padded: np.ndarray, grouped_sheets: List[str], y_array: np.ndarray) -> pd.DataFrame:
    y_pred = model.predict(X_padded).flatten()
    y_true = y_array.flatten()

    df = pd.DataFrame({
        "SheetName": grouped_sheets,
        "Actual": y_true,
        "Predicted": y_pred,
    }).sort_values(by="SheetName").reset_index(drop=True)

    print(df)

    plt.figure(figsize=(16, 8))
    plt.plot(df["SheetName"], df["Actual"], label="Actual", marker="o")
    plt.plot(df["SheetName"], df["Predicted"], label="Predicted", marker="x")
    plt.xticks(rotation=90)
    plt.xlabel("Crystal (SheetName)")
    plt.ylabel("Detector Grade Portion (%)")
    plt.title("Actual vs Predicted")
    plt.legend()
    plt.tight_layout()
    plt.show()

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train detector grade prediction model.")
    parser.add_argument("--data", default="strict_full_converted_data.csv", help="Path to CSV dataset.")
    parser.add_argument("--model-dir", default="models", help="Directory to save the best model.")
    args = parser.parse_args()

    X_padded, y_array, grouped_sheets = load_and_preprocess(args.data)
    model = train_model(X_padded, y_array, model_dir=args.model_dir)
    predict_and_sort(model, X_padded, grouped_sheets, y_array)


if __name__ == "__main__":
    main()
