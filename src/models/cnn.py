from tensorflow import keras
from tensorflow.keras import layers


def build_cnn(pictures, seed, cfg):
    keras.utils.set_random_seed(seed)
    norm = layers.Normalization(axis=None)
    norm.adapt(pictures)
    height, width = pictures.shape[1:]
    cnn = keras.Sequential([
        keras.Input(shape=(height, width)),
        norm,
        layers.Reshape((height, width, 1)),
        layers.Conv2D(16, 3, padding="same", activation="relu"),
        layers.MaxPooling2D((2, 4)),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D((2, 4)),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    cnn.compile(optimizer=keras.optimizers.Adam(cfg["learning_rate"]), loss="binary_crossentropy",
                metrics=["accuracy"])
    return cnn

def combine(models):
    inputs = keras.Input(shape=models[0].input_shape[1:])
    outputs = layers.Average()([m(inputs) for m in models])
    return keras.Model(inputs, outputs)


if __name__ == "__main__":
    import numpy as np

    from src.config import load_config

    cfg = load_config()
    pictures = np.load(cfg["processed_folder"] + "/pictures.npy", mmap_mode="r")[:100, :cfg["mel_rows"], :]
    build_cnn(pictures, 0, cfg).summary()