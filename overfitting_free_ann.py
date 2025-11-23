# Created the Artificial Neural Networks (ANNs) 
# Also Solving Overfitting Problem using Dropout, Batch Normalization and L2Regularization 

import pandas as pd
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# Set random seeds for reproducibility
torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

df = pd.read_csv("/content/sample_data/fashion-mnist_train.csv")
df.head()

df.shape

# Create a 4x4 grid of images
fig, axes = plt.subplots(4, 4, figsize=(10, 10))
fig.suptitle("4x4 Grid of Images", fontsize=16)

#Plot the first 16 images from the dataset
for i, ax in enumerate(axes.flat):
    img = df.iloc[i, 1:].values.reshape(28, 28) # Reshape to 28x28
    ax.imshow(img, cmap='gray') # Display in grayscale
    ax.axis('off') # Remove axis for a cleaner look
    ax.set_title(f"Label: {df.iloc[i, 0]}") # Show Label

plt.tight_layout()
plt.show()

#train test split

X = df.iloc[:, 1:].values
y = df.iloc[:, 0].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling the features

X_train = X_train / 255.0
X_test = X_test / 255.0

X_train

class CustomDataset(Dataset):

  def __init__(self, feature, labels):
    self.features = torch.tensor(feature, dtype=torch.float32)
    self.labels = torch.tensor(labels, dtype=torch.long)

  def __len__(self):
    return len(self.features)

  def __getitem__(self, idx):
    return self.features[idx], self.labels[idx]

#Create train dataset object
train_dataset = CustomDataset(X_train, y_train)
#Create test dataset object
test_dataset = CustomDataset(X_test, y_test)

#Create train and teat loader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

#define NN class

class MyNN(nn.Module):

  def __init__(self, num_features):

    super().__init__()
    self.model = nn.Sequential(
        nn.Linear(num_features, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(128, 64),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(64, 10)
    )

  def forward(self, x):
      return self.model(x)

#Set learning rate and epochs
epochs = 100
learning_rate = 0.1

#instatiate the Model
model = MyNN(X_train.shape[1])
model = model.to(device)

#loss function
criterion = nn.CrossEntropyLoss()

#optimizer
optimizer = optim.SGD(model.parameters(), lr=learning_rate, weight_decay=1e-4)

len(train_loader)

# Training Loop

for epoch in range(epochs):

  total_epoch_loss = 0

  for batch_features, batch_labels in train_loader:

    # Move data to GPU
    batch_features = batch_features.to(device)
    batch_labels = batch_labels.to(device)

    #Forward pass
    outputs = model(batch_features)

    #Calculate loss
    loss = criterion(outputs, batch_labels)

    #back pass and clear the gradient
    optimizer.zero_grad()
    loss.backward()

    #update grads
    optimizer.step()

    total_epoch_loss += loss.item()

  avg_loss = total_epoch_loss / len(train_loader)
  print(f"Epoch: {epoch+1}, Loss: {avg_loss:.4f}")

#Set Model to Evaluation Mode

model.eval()

# Evaluation code

total = 0
correct = 0

with torch.no_grad():

  for batch_features, batch_labels in test_loader:

    #move data to GPU
    batch_features = batch_features.to(device)
    batch_labels = batch_labels.to(device)

    output = model(batch_features)

    _, predicted = torch.max(output, 1)

    total = total + batch_labels.shape[0]

    correct = correct + (predicted == batch_labels).sum().item()

print(correct, total)
print(f"Accuracy: {correct/total}")