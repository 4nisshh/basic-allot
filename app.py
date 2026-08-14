from flask import Flask, request, jsonify, render_template
import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import io

app = Flask(__name__)

# Define the model architecture (same as in mlasdf.py)
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 10)
)

# Load the trained model
model.load_state_dict(torch.load('model.pth'))
model.eval()

def preprocess_image(img):
    img = img.convert("L")
    img = img.resize((28, 28))
    arr = np.array(img)
    if arr.mean() > 127:
        arr = 255 - arr
    arr = arr / 255.0
    tensor = torch.tensor(arr, dtype=torch.float32).view(1, 784)
    return tensor

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return jsonify({'error': 'Use POST method to upload an image for prediction'})
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    if file:
        try:
            img = Image.open(io.BytesIO(file.read()))
            img_tensor = preprocess_image(img)
            with torch.no_grad():
                out = model(img_tensor)
                probs = torch.softmax(out, dim=1)[0]
                top3_probs, top3_classes = torch.topk(probs, 3)
                predictions = [
                    {'digit': int(cls), 'confidence': float(prob)}
                    for cls, prob in zip(top3_classes, top3_probs)
                ]
            return jsonify({'predictions': predictions})
        except Exception as e:
            return jsonify({'error': 'Invalid image file'})

if __name__ == '__main__':
    app.run(debug=True)
