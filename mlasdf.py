import pandas as pd
import torch
import os
import matplotlib.pyplot as plt

train_path = r"D:\MLproject\mnist_train.csv"
test_path  = r"D:\MLproject\mnist_test.csv"

print(os.listdir(r"D:\MLproject"))

df_train = pd.read_csv(train_path)
df_test = pd.read_csv(test_path)

df_val = df_train.sample(n=10000, random_state=42)
df_train = df_train.drop(df_val.index)

x_train = torch.tensor(df_train.drop('label', axis=1).values, dtype=torch.float32) / 255.0
y_train = torch.tensor(df_train['label'].values, dtype=torch.long)
x_valid = torch.tensor(df_val.drop('label', axis=1).values, dtype=torch.float32) / 255.0
y_valid = torch.tensor(df_val['label'].values, dtype=torch.long)
x_test = torch.tensor(df_test.drop('label', axis=1).values, dtype=torch.float32) / 255.0
y_test = torch.tensor(df_test['label'].values, dtype=torch.long)

plt.imshow(x_train[0].view(28, 28), cmap='gray')
plt.title(f"Label: {y_train[0].item()}")
plt.show()

from torch.utils.data import TensorDataset, DataLoader

ds_train = TensorDataset(x_train, y_train)
ds_valid = TensorDataset(x_valid, y_valid)
ds_test  = TensorDataset(x_test, y_test)

dl_train = DataLoader(ds_train, batch_size=64, shuffle=True)
dl_valid = DataLoader(ds_valid, batch_size=64)
dl_test  = DataLoader(ds_test, batch_size=64)

import torch.optim as optim
from torch.optim.lr_scheduler import StepLR

def train_epoch(model, optimizer, dl, loss_func):
    model.train()
    for xb, yb in dl:
        optimizer.zero_grad()
        preds = model(xb)
        loss = loss_func(preds, yb)
        loss.backward()
        optimizer.step()

def eval_model(model, dl, loss_func):
    model.eval()
    total_loss = 0
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for xb, yb in dl:
            preds = model(xb)
            loss = loss_func(preds, yb)
            total_loss += loss.item()
            predicted = preds.argmax(dim=1)
            total_correct += (predicted == yb).sum().item()
            total_samples += yb.size(0)
    avg_loss = total_loss / len(dl)
    accuracy = total_correct / total_samples
    print(f"Loss: {avg_loss:.5f}, Accuracy: {accuracy:.5f}")
    model.train()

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

loss_func = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

num_epochs = 50

for epoch in range(num_epochs):
    print(f"Epoch {epoch+1}/{num_epochs}")
    train_epoch(model, optimizer, dl_train, loss_func)
    eval_model(model, dl_valid, loss_func)
    scheduler.step()

print("Testing:")
eval_model(model, dl_test, loss_func)

import seaborn as sns
import torch.nn.functional as F

def confidence_matrix_plot(model, dl_test, num_classes=10):
    model.eval()
    conf_matrix = torch.zeros(num_classes, num_classes)
    with torch.no_grad():
        for xb, yb in dl_test:
            logits = model(xb)
            probs = F.softmax(logits, dim=1)
            predicted = probs.argmax(dim=1)
            for t, p, prob in zip(yb, predicted, probs):
                conf_matrix[t, p] += prob[p]
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix.numpy(), annot=True, fmt=".2f", cmap="Reds")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confidence-Weighted Confusion Matrix")
    plt.show()

confidence_matrix_plot(model, dl_test)

# Save the trained model
torch.save(model.state_dict(), 'model.pth')
print("Model saved to model.pth")

from PIL import Image
import numpy as np

def preprocess_image(img_path):
    img = Image.open(img_path).convert("L")
    img = img.resize((28, 28))
    arr = np.array(img)
    if arr.mean() > 127:
        arr = 255 - arr
    arr = arr / 255.0
    tensor = torch.tensor(arr, dtype=torch.float32).view(1, 784)
    return tensor

def predict_image(img_path, model):
    model.eval()
    img_tensor = preprocess_image(img_path)
    with torch.no_grad():
        out = model(img_tensor)
        pred = out.argmax(dim=1).item()
    return pred

img_path = r"D:\MLproject\digit.jpg"
print("Prediction:", predict_image(img_path, model))
