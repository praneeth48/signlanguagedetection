import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import TensorBoard

# ✅ Must match your collect_data.py actions
actions = np.array(["hello", "thanks", "sorry","idle"])

import os
# Handle both locations: MP_Data in same folder OR parent folder
if os.path.exists("MP_Data"):
    DATA_PATH = "MP_Data"
else:
    DATA_PATH = os.path.join("..", "MP_Data")
no_sequences = 10
sequence_length = 30

label_map = {label: num for num, label in enumerate(actions)}


def load_data():
    sequences, labels = [], []

    for action in actions:
        for sequence in range(no_sequences):
            window = []
            for frame_num in range(sequence_length):
                npy_path = os.path.join(DATA_PATH, action, str(sequence), f"{frame_num}.npy")

                if not os.path.exists(npy_path):
                    print(f"❌ Missing file: {npy_path}")
                    return None, None

                res = np.load(npy_path)
                window.append(res)

            sequences.append(window)
            labels.append(label_map[action])

    return np.array(sequences), np.array(labels)


def build_model(output_shape, input_dim=1662):
    model = Sequential()
    model.add(LSTM(64, return_sequences=True, activation="relu", input_shape=(30, input_dim)))
    model.add(LSTM(128, return_sequences=True, activation="relu"))
    model.add(LSTM(64, return_sequences=False, activation="relu"))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(32, activation="relu"))
    model.add(Dense(output_shape, activation="softmax"))

    model.compile(optimizer="Adam", loss="categorical_crossentropy", metrics=["categorical_accuracy"])
    return model


if __name__ == "__main__":
    print("Loading training data...")

    X, y = load_data()

    if X is None:
        print("Data loading failed. Collect data again properly.")
        exit()

    y = to_categorical(y).astype(int)

    print("Dataset shape:")
    print("X:", X.shape)
    print("y:", y.shape)

    input_dim = X.shape[2]
    print(f"Using input feature dim: {input_dim}")
    
    if input_dim != 1662:
        print(f"⚠️  WARNING: Expected 1662 features but got {input_dim}")
        print("Make sure collect_data.py includes pose + face + hands")


    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05)

    log_dir = os.path.join("Logs")
    tb_callback = TensorBoard(log_dir=log_dir)

    print("Building model...")
    model = build_model(output_shape=actions.shape[0], input_dim=input_dim)

    print("✅ Training started...")
    model.fit(X_train, y_train, epochs=30, callbacks=[tb_callback])

    print("✅ Evaluating model...")
    loss, acc = model.evaluate(X_test, y_test)
    print("Test Accuracy:", acc)

    print("✅ Saving model as action.h5 ...")
    model.save("action.h5")

    print("✅ Done! action.h5 saved successfully.")
