from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import json, requests

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load pretrained ImageNet model
model = tf.keras.applications.EfficientNetB0(weights='imagenet')

# Load ImageNet class labels
CLASS_INDEX = json.loads(
    requests.get(
        'https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json'
    ).text
)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    image_name = None
    confidence = None

    if request.method == 'POST':
        file = request.files.get('image')

        if file:
            image_name = file.filename
            image_path = os.path.join(UPLOAD_FOLDER, image_name)
            file.save(image_path)

            img = Image.open(image_path).convert('RGB').resize((224, 224))
            img_array = np.array(img)
            img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)
            img_array = np.expand_dims(img_array, axis=0)

            preds = model.predict(img_array)
            idx = np.argmax(preds)
            prediction = CLASS_INDEX[str(idx)][1]
            confidence = round(float(preds[0][idx]) * 100, 2)

    return render_template(
        'index.html',
        prediction=prediction,
        image_name=image_name,
        confidence=confidence
    )

if __name__ == '__main__':
    app.run(debug=True)
