from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16, MobileNet, Xception
from tensorflow.keras.optimizers import Adam


def build_custom_cnn(img_size=299, num_classes=4):
    model = models.Sequential([
        layers.Input(shape=(img_size, img_size, 3)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(256, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_vgg16(img_size=299, num_classes=4):
    base_model = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3)
    )
    for layer in base_model.layers:
        layer.trainable = False

    model = models.Sequential([
        base_model,
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.7),
        layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_mobilenet(img_size=299, num_classes=4):
    base_model = MobileNet(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3)
    )
    for layer in base_model.layers:
        layer.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.7),
        layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_xception(img_size=299, num_classes=4):
    base_model = Xception(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3)
    )

    # The notebook fine-tunes the final 30 layers.
    for layer in base_model.layers[-30:]:
        layer.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def train_model(model, train_gen, val_gen, epochs=10):
    """Train a model using the notebook's generator-based training approach."""
    return model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs
    )
