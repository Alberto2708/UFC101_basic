import pickle
import numpy as np
from sklearn.model_selection import train_test_split
import torch

# === CARGA DEL ARCHIVO ===
with open("dataset/UCF101_2D.pkl", "rb") as f:
    data = pickle.load(f)

annotations = data["annotations"]

print(f"Total samples: {len(annotations)}")


MAX_FRAMES = 50  # recortamos o rellenamos a 50 frames
NUM_KEYPOINTS = 17  # puede variar (17 o 18)
DIM = 2  # (x, y)

def preprocess_sample(ann):
    keypoint = ann["keypoint"]
    label = ann["label"]

    # Tomamos solo la primera persona si hay varias
    if keypoint.shape[0] > 1:
        keypoint = keypoint[0]

    # keypoint: (T, V, C)
    T = keypoint.shape[0]

    # Normalizar coordenadas (0-1)
    keypoint = (keypoint - keypoint.min()) / (keypoint.max() - keypoint.min() + 1e-6)


    if T > MAX_FRAMES:
        keypoint = keypoint[:MAX_FRAMES]
    elif T < MAX_FRAMES:
        pad = np.zeros((MAX_FRAMES - T, keypoint.shape[1], keypoint.shape[2]))
        keypoint = np.concatenate([keypoint, pad], axis=0)


    keypoint = keypoint.reshape(MAX_FRAMES, -1)

    return keypoint, label


X, y = [], []
for ann in annotations:
    x_i, y_i = preprocess_sample(ann)
    X.append(x_i)
    y.append(y_i)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)

print("X shape:", X.shape)  # (num_samples, frames, features)
print("y shape:", y.shape)

from torch.utils.data import Dataset, DataLoader

class SkeletonDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# División train/val
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y)

train_ds = SkeletonDataset(X_train, y_train)
val_ds = SkeletonDataset(X_val, y_val)

train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=32)


import torch.nn as nn

class SkeletonLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])  # última salida temporal
        out = self.fc(out)
        return out


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_classes = len(set(y))
input_dim = X.shape[2]
model = SkeletonLSTM(input_dim, hidden_dim=128, num_classes=num_classes).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(10):
    model.train()
    total_loss = 0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss={total_loss/len(train_dl):.4f}")


from sklearn.metrics import accuracy_score

model.eval()
y_true, y_pred = [], []

with torch.no_grad():
    for xb, yb in val_dl:
        preds = model(xb.to(device))
        pred_labels = preds.argmax(dim=1).cpu().numpy()
        y_true.extend(yb.numpy())
        y_pred.extend(pred_labels)

acc = accuracy_score(y_true, y_pred)
print(f"Validation Accuracy: {acc:.3f}")
