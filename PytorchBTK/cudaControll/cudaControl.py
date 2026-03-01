import torch

print("CUDA kullanılabilir mi ?", torch.cuda.is_available())

print("GPU sayısı: ", torch.cuda.device_count())

print("Mevcut GPU: ", torch.cuda.current_device()) # 0 olması Anakartun basit ekran kartı demektir

print("GPU adı: ", torch.cuda.get_device_name())

print("GPU yetenekleri: ", torch.cuda.get_device_capability(torch.cuda.current_device()))


#%% Alt taraf GPU'da çalıştırma örneği

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import time

# Create data (X: input, Y: output)
X = torch.rand(1000, 10)  # 1000 samples, 10 features
Y = torch.randint(0, 2, (1000,))  # Binary classification (0 or 1)

# Move data to GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X, Y = X.to(device), Y.to(device)

# Define model
class SimpleANN(nn.Module):
    def __init__(self):
        super(SimpleANN, self).__init__()
        self.fc1 = nn.Linear(10, 32)  # 10 input -> 32 neurons in hidden layer
        self.fc2 = nn.Linear(32, 16)  # 32 -> 16 neurons in second hidden layer
        self.fc3 = nn.Linear(16, 2)   # 16 -> 2 output (classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)  # No activation in last layer (CrossEntropyLoss includes softmax)
        return x

# Create model and move it to GPU
model = SimpleANN().to(device)

# Print device information
print("Using device:", device)
print("Model is on:", next(model.parameters()).device)
print("X tensor is on:", X.device)

# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()  # Multi-class classification
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Manage dataset with DataLoader
dataset = TensorDataset(X, Y)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# Train model and track time
start_time = time.time()

epochs = 10
for epoch in range(epochs):
    for batch_X, batch_Y in dataloader:
        optimizer.zero_grad()  # Reset gradients
        outputs = model(batch_X)  # Get model predictions
        loss = criterion(outputs, batch_Y)  # Compute loss
        loss.backward()  # Backpropagation
        optimizer.step()  # Update weights

    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

end_time = time.time()
print(f"Training Time: {end_time - start_time:.2f} seconds")

# Print memory usage info
print(f"Allocated Memory: {torch.cuda.memory_allocated(device) / 1024**2:.2f} MB")
print(f"Cached Memory: {torch.cuda.memory_reserved(device) / 1024**2:.2f} MB")