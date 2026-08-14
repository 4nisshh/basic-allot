from PIL import Image
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(64, 10)
)

model.load_state_dict(torch.load('model.pth'))
model.eval()

def preprocess_image(img_path):
    img = Image.open(img_path).convert("L")
    img = img.resize((28, 28))
    arr = list(img.getdata())
    if sum(arr) / len(arr) > 127:
        arr = [255 - x for x in arr]
    arr = [x / 255.0 for x in arr]
    tensor = torch.tensor(arr, dtype=torch.float32).view(1, 784)
    return tensor

img_tensor = preprocess_image('digit.jpg')
with torch.no_grad():
    out = model(img_tensor)
    probs = torch.softmax(out, dim=1)[0]
    top3_probs, top3_classes = torch.topk(probs, 3)
    predictions = [
        {'digit': int(cls), 'confidence': float(prob)}
        for cls, prob in zip(top3_classes, top3_probs)
    ]
print(predictions)
