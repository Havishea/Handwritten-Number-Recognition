"""
Handwritten Digit Recognition
This script trains a convolutional neural network (CNN) on the MNIST dataset of handwritten digits and uses it to predict digits from images in the 'digits' folder. The model is saved as
to run: cd into project and go into venv by "source venv/bin/activate" then run "python main.py"

"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize to [0, 1] consistently — same normalization used at inference time
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# CNN expects (samples, height, width, channels)
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# Training — comment out this block after the model is saved to skip retraining
"""
datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rotation_range=12,
    width_shift_range=0.12,
    height_shift_range=0.12,
    zoom_range=0.12,
    shear_range=8,
)
datagen.fit(x_train)

model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2, 2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(10, activation='softmax'),
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(datagen.flow(x_train, y_train, batch_size=64), epochs=15, validation_data=(x_test, y_test))
model.save('handwritten.keras')
"""

model = tf.keras.models.load_model('handwritten.keras')

loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Test accuracy: {accuracy * 100:.2f}%  |  Test loss: {loss:.4f}\n")


def preprocess_digit(gray_img):
    """Crop to the digit's bounding box, resize to fit a 20x20 box, then
    center it in a 28x28 canvas by center of mass — matching how MNIST
    digits themselves were originally prepared."""
    inv = np.invert(gray_img)
    _, thresh = cv2.threshold(inv, 30, 255, cv2.THRESH_BINARY)
    x, y, w, h = cv2.boundingRect(cv2.findNonZero(thresh))
    digit = inv[y:y + h, x:x + w]

    if w > h:
        new_w, new_h = 20, max(1, round(h * 20 / w))
    else:
        new_h, new_w = 20, max(1, round(w * 20 / h))
    digit_resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = digit_resized

    total = canvas.astype(float).sum()
    ys, xs = np.indices(canvas.shape)
    cy, cx = (ys * canvas).sum() / total, (xs * canvas).sum() / total
    shift = np.float32([[1, 0, 13.5 - cx], [0, 1, 13.5 - cy]])
    return cv2.warpAffine(canvas, shift, (28, 28))


for filename in sorted(os.listdir('digits'), key=lambda f: int(f.split('_')[1].split('.')[0])):
    path = os.path.join('digits', filename)
    try:
        raw = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = preprocess_digit(raw).astype('float32') / 255.0
        img = img.reshape(1, 28, 28, 1)

        prediction = model.predict(img, verbose=0)
        predicted_digit = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        print(f"{filename}: predicted {predicted_digit}  (confidence: {confidence:.1f}%)")
        plt.imshow(img.reshape(28, 28), cmap=plt.cm.binary)
        plt.title(f"Predicted: {predicted_digit} ({confidence:.1f}%)")
        plt.show()
    except Exception as e:
        print(f"{filename}: Error — {e}")
