# src/evaluate.py
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

model = tf.keras.models.load_model("../models/best_model.h5")

test_dir = "../data/images/test"
IMG_SIZE = (224,224)
BATCH_SIZE = 16

test_gen = ImageDataGenerator(rescale=1./255)
test_data = test_gen.flow_from_directory(test_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False)

loss, acc = model.evaluate(test_data)
print(f"Test Accuracy: {acc*100:.2f}%")
