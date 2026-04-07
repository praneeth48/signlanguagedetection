import os
import json
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping, ModelCheckpoint

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

actions = np.array(["hello", "thanks", "sorry", "idle"])

DATA_PATH = os.path.join(SCRIPT_DIR, "..", "MP_Data")
no_sequences = 25
sequence_length = 30
INPUT_DIM = 258

label_map = {label: num for num, label in enumerate(actions)}


def load_data():
    sequences, labels = [], []

    for action in actions:
        for sequence in range(no_sequences):
            window = []
            for frame_num in range(sequence_length):
                npy_path = os.path.join(DATA_PATH, action, str(sequence), f"{frame_num}.npy")

                if not os.path.exists(npy_path):
                    print(f"Missing file: {npy_path}")
                    return None, None

                res = np.load(npy_path)
                window.append(res)

            sequences.append(window)
            labels.append(label_map[action])

    return np.array(sequences), np.array(labels)


def compute_scaler(X_train):
    """Compute per-feature mean and std from training data."""
    flat = X_train.reshape(-1, X_train.shape[-1])
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std[std < 1e-8] = 1.0
    return mean, std


def normalize(X, mean, std):
    return (X - mean) / std


def save_scaler(mean, std, path):
    data = {"mean": mean.tolist(), "std": std.tolist()}
    with open(path, "w") as f:
        json.dump(data, f)
    print(f"Scaler saved to {path}")


def augment_data(X, y, noise_std=0.005, temporal_shift_max=2):
    """Generate augmented copies: Gaussian noise, temporal shifts, and hand mirroring."""
    augmented_X, augmented_y = [], []

    for i in range(len(X)):
        seq = X[i]
        label = y[i]

        # Gaussian noise
        noisy = seq + np.random.normal(0, noise_std, seq.shape)
        augmented_X.append(noisy)
        augmented_y.append(label)

        # Stronger Gaussian noise
        noisy2 = seq + np.random.normal(0, noise_std * 2, seq.shape)
        augmented_X.append(noisy2)
        augmented_y.append(label)

        # Temporal shift: roll the sequence by a few frames
        shift = np.random.randint(-temporal_shift_max, temporal_shift_max + 1)
        if shift != 0:
            shifted = np.roll(seq, shift, axis=0)
            augmented_X.append(shifted)
            augmented_y.append(label)

        # Mirror: swap left hand and right hand keypoints
        # Layout: pose[0:132], left_hand[132:195], right_hand[195:258]
        mirrored = seq.copy()
        mirrored[:, 132:195], mirrored[:, 195:258] = seq[:, 195:258], seq[:, 132:195]
        augmented_X.append(mirrored)
        augmented_y.append(label)

    aug_X = np.array(augmented_X)
    aug_y = np.array(augmented_y)
    return np.concatenate([X, aug_X]), np.concatenate([y, aug_y])


def build_model(output_shape, input_dim=INPUT_DIM):
    model = Sequential()
    model.add(LSTM(64, return_sequences=True, activation="tanh",
                   input_shape=(sequence_length, input_dim),
                   dropout=0.3, recurrent_dropout=0.3))
    model.add(LSTM(128, return_sequences=True, activation="tanh",
                   dropout=0.3, recurrent_dropout=0.3))
    model.add(LSTM(64, return_sequences=False, activation="tanh",
                   dropout=0.3, recurrent_dropout=0.3))
    model.add(Dense(64, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(32, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(output_shape, activation="softmax"))

    model.compile(optimizer="Adam", loss="categorical_crossentropy", metrics=["categorical_accuracy"])
    return model


if __name__ == "__main__":
    print("Loading training data...")

    X, y = load_data()

    if X is None:
        print("Data loading failed. Collect data again properly.")
        exit()

    print("Dataset shape:")
    print("X:", X.shape)
    print("y:", y.shape)

    input_dim = X.shape[2]
    print(f"Using input feature dim: {input_dim}")

    if input_dim != INPUT_DIM:
        print(f"WARNING: Expected {INPUT_DIM} features but got {input_dim}.")
        print("Make sure collect_data.py extract_keypoints matches this script.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Train: {X_train.shape[0]} sequences, Test: {X_test.shape[0]} sequences")

    # Compute normalization from training data only (no data leakage)
    mean, std = compute_scaler(X_train)
    scaler_path = os.path.join(SCRIPT_DIR, "..", "scaler.json")
    save_scaler(mean, std, scaler_path)

    X_train = normalize(X_train, mean, std)
    X_test = normalize(X_test, mean, std)

    # Augment training data (after normalization so augmented noise is in normalized space)
    y_train_cat = to_categorical(y_train).astype(int)
    y_test_cat = to_categorical(y_test).astype(int)

    X_train, y_train_cat = augment_data(X_train, y_train_cat)
    print(f"After augmentation: {X_train.shape[0]} training sequences")

    # Shuffle augmented data
    shuffle_idx = np.random.permutation(len(X_train))
    X_train = X_train[shuffle_idx]
    y_train_cat = y_train_cat[shuffle_idx]

    log_dir = os.path.join(SCRIPT_DIR, "..", "Logs", "train")
    os.makedirs(log_dir, exist_ok=True)
    tb_callback = TensorBoard(log_dir=log_dir)

    early_stop = EarlyStopping(
        monitor="val_loss", patience=15, restore_best_weights=True
    )

    model_path = os.path.join(SCRIPT_DIR, "..", "action.h5")
    checkpoint = ModelCheckpoint(
        model_path, monitor="val_loss", save_best_only=True
    )

    print("Building model...")
    model = build_model(output_shape=len(actions), input_dim=input_dim)
    model.summary()

    print("Training started...")
    model.fit(
        X_train, y_train_cat,
        validation_data=(X_test, y_test_cat),
        epochs=100,
        batch_size=8,
        callbacks=[tb_callback, early_stop, checkpoint],
    )

    print("Evaluating model...")
    loss, acc = model.evaluate(X_test, y_test_cat)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {acc:.4f}")

    print(f"Best model saved to {model_path}")
