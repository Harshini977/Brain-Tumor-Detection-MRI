import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.xception import preprocess_input


def opencv_preprocess(image):
    """Preprocessing used for the Custom CNN, VGG16 and MobileNet notebooks."""
    image = (image * 255).astype(np.uint8) if image.max() <= 1 else image.astype(np.uint8)

    # Gaussian Blur
    blurred = cv2.GaussianBlur(image, (3, 3), 0)

    # Histogram Equalization in YUV colour space
    img_yuv = cv2.cvtColor(blurred, cv2.COLOR_RGB2YUV)
    img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
    processed = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)

    return processed / 255.0


def create_opencv_generators(data_dir, img_size=299, batch_size=32, validation_split=0.2):
    """Create training and validation generators using the notebook's OpenCV function."""
    datagen = ImageDataGenerator(
        preprocessing_function=opencv_preprocess,
        validation_split=validation_split
    )

    train_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="sparse",
        subset="training"
    )

    val_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="sparse",
        subset="validation"
    )
    return datagen, train_gen, val_gen


def create_xception_generators(data_dir, img_size=299, batch_size=32, validation_split=0.2):
    """Create generators using Keras Xception's preprocess_input, as in the notebook."""
    datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=validation_split
    )

    train_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="sparse",
        subset="training"
    )

    val_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="sparse",
        subset="validation"
    )
    return datagen, train_gen, val_gen
