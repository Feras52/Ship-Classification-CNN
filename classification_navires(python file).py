#pip install -q torch datasets scikit-learn matplotlib numpy

import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay)

device = torch.device("cpu")
torch.manual_seed(40)
np.random.seed(40)

dataset = load_dataset("jonathan-roberts1/Ships-In-Satellite-Imagery")
print(dataset)

# Vérifier la 1er image
image1 = dataset["train"][0]["image"]
print("Image 1: ")
plt.imshow(image1)
plt.show()

label1 = dataset["train"][0]["label"]
print("Label 1: ", label1)
print("Taille: ", image1.size)
print("Mode: ", image1.mode)
# 0: Ship, 1: No Ship

# compter les images pour chaque categorie
labels = dataset["train"]["label"]
print("\nShip: ", labels.count(0))
print("No Ship: ", labels.count(1))

# remplir 2 listes (pour ship et no ship) en utilisant ces indices dans le dataset, puis selectionner 400 à partir de la liste de ship et 1200 à partir de no ship. puis les combiner (avec shuffle)

ship_list_indices = []
noship_list_indices = []

for i, label in enumerate(labels):
  if label == 0:
    ship_list_indices.append(i)
  else:
    noship_list_indices.append(i)

np.random.shuffle(ship_list_indices)
np.random.shuffle(noship_list_indices)

selected_indices = ship_list_indices[:400] + noship_list_indices[:1200]
np.random.shuffle(selected_indices)

new_dataset = dataset["train"].select(selected_indices)

print("Tot images: ", len(new_dataset))
print("Nb de ship: ", new_dataset["label"].count(0))
print("Nb de no ship: ", new_dataset["label"].count(1))

# chart
plt.bar(["Ship", "No Ship"], [400, 1200])

plt.title("Distribution de Dataset")
plt.xlabel("Class")
plt.ylabel("Nombre d'images")

plt.show()

# Afficher 4 ships & 4 no ships

nb = 0
for i in range(len(new_dataset)):
    if new_dataset[i]["label"] == 0:
        nb += 1
        plt.subplot(2, 4, nb)
        plt.imshow(new_dataset[i]["image"])
        plt.axis("off")
        plt.title("Ship")

        if nb == 4:
            break

# Display 4 no-ship images
nb = 0
for i in range(len(new_dataset)):
    if new_dataset[i]["label"] == 1:
        nb += 1
        plt.subplot(2, 4, nb + 4)
        plt.imshow(new_dataset[i]["image"])
        plt.axis("off")
        plt.title("No Ship")

        if nb == 4:
            break

plt.show()

# Inverser les labels
labels_original = new_dataset["label"]

labels = []

for label in labels_original:
  if label == 0:
    labels.append(1)
  else:
    labels.append(0)

print("Ship: ", labels.count(1))
print("No Ship: ", labels.count(0))

#on utilise stratify = labels pour préserver la répartition : 25% ship, 75% no ship.
image_train, image_temp, label_train, label_temp = train_test_split(new_dataset["image"], labels, test_size=0.30, stratify=labels, random_state=40)

image_valid, image_test, label_valid, label_test = train_test_split(image_temp, label_temp, test_size=0.50, stratify=label_temp, random_state=40)

print("Taille d'image_train: ", len(image_train))
print("Taille d'image_valid: ", len(image_valid))
print("Taille d'image_test: ", len(image_test))

X_train = np.array(image_train)
X_valid = np.array(image_valid)
X_test = np.array(image_test)

y_train = np.array(label_train)
y_valid = np.array(label_valid)
y_test = np.array(label_test)

print(X_train.shape)
print(X_valid.shape)
print(X_test.shape)

X_train = X_train / 255.0
X_valid = X_valid / 255.0
X_test = X_test / 255.0

print("Minimum pixel value:", X_train.min())
print("Maximum pixel value:", X_train.max())

#On utilise float32 car le modèle effectuera une classification binaire avec BCEWithLogitsLoss, qui attend des étiquettes en virgule flottante.

# Pour les images
print("------ Images ------")
X_train = torch.tensor(X_train, dtype=torch.float32).permute(0, 3, 1, 2)
X_valid = torch.tensor(X_valid, dtype=torch.float32).permute(0, 3, 1, 2)
X_test = torch.tensor(X_test, dtype=torch.float32).permute(0, 3, 1, 2)

print(X_train.shape)
print(X_valid.shape)
print(X_test.shape)

#Pour les étiquettes
print("----- Etiquettes----")
y_train = torch.tensor(y_train, dtype=torch.float32)
y_valid = torch.tensor(y_valid, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

print(y_train.shape)
print(y_valid.shape)
print(y_test.shape)

from torch.utils.data import TensorDataset, DataLoader

train_dataset = TensorDataset(X_train, y_train)
valid_dataset = TensorDataset(X_valid, y_valid)
test_dataset = TensorDataset(X_test, y_test)

#créers les DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=32)
test_loader = DataLoader(test_dataset, batch_size=32)

import torch.nn as nn

class ShipCNN(nn.Module):

    def __init__(self):
        super(ShipCNN, self).__init__()

        # Les 3 couches convolutives
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, kernel_size=3, padding=1)

        # Couche Pooling
        self.pool = nn.MaxPool2d(kernel_size=2)

        # Fully connected layers
        self.fc1 = nn.Linear(3200, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
      x = self.pool(torch.relu(self.conv1(x)))
      x = self.pool(torch.relu(self.conv2(x)))
      x = self.pool(torch.relu(self.conv3(x)))

      x = torch.flatten(x, 1)

      x = torch.relu(self.fc1(x))
      x = self.fc2(x)

      return x

modele = ShipCNN()
# resume
print(modele)

# nombre de paramètres
tot = 0
for parameter in modele.parameters():
  tot = tot + parameter.numel()
print("Nombre de paramètres: ",tot)


# Loss Function
loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0]))

# Optimizer
optimizer = torch.optim.Adam(modele.parameters(), lr=0.001)

num_epochs = 12
patience = 3

# stocker les valeurs de loss function (les moyennes par epoque)
train_losses = []
valid_losses = []

# Early stopping
best_valid_loss = float("inf")
epochs_without_improvement = 0

for epoch in range(num_epochs):
    # Entrainement
    modele.train()
    total_train_loss = 0

    for images, labels_batch in train_loader:

        # Forward pass
        outputs = modele(images).squeeze(1)

        # Calculate loss
        loss = loss_function(outputs, labels_batch)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Update weights
        optimizer.step()

        total_train_loss += loss.item() * images.size(0)  #.item pour convertir tensor -> valeur normale ; multiplier par images.size(0) car dernier lot peut avoir nombre inconnus d'images

    train_loss = total_train_loss / len(train_dataset)
    train_losses.append(train_loss)

    # Validation
    modele.eval()
    total_valid_loss = 0

    with torch.no_grad(): # ne pas calculer ou stocker les valeurs de gradients

        for images, labels_batch in valid_loader:

            outputs = modele(images).squeeze(1) # [32,1] -> [32]
            loss = loss_function(outputs, labels_batch)

            total_valid_loss += loss.item() * images.size(0)

    valid_loss = total_valid_loss / len(valid_dataset)
    valid_losses.append(valid_loss)

    # Early Stopping

    if valid_loss < best_valid_loss:

      best_valid_loss = valid_loss
      epochs_without_improvement = 0

      torch.save(modele.state_dict(), "meilleur_modele.pth")

    else:
      epochs_without_improvement += 1

      if epochs_without_improvement == patience:
          print("Early stopping!")
          break


    print("Epoch:", epoch + 1, "Training Loss:", train_loss,"Validation Loss:", valid_loss)
modele.load_state_dict(torch.load("meilleur_modele.pth", map_location=device))

plt.figure(figsize=(8, 5))

plt.plot(train_losses, label="Training Loss")
plt.plot(valid_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training & Validation Loss")

plt.legend()
plt.grid()

plt.show()

# Testing

modele.eval()

with torch.no_grad():

    outputs = modele(X_test).squeeze(1)

    proba = torch.sigmoid(outputs)

    predicts = (proba >= 0.5).int()

y_pred = predicts.numpy()

print("Predictions:", y_pred[:20])
print("Actual labels:", y_test[:20].numpy())
print("Number of predictions:", len(y_pred))

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred, zero_division=0)

recall = recall_score(y_test, y_pred, zero_division=0)

f1 = f1_score(y_test, y_pred, zero_division=0)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)

cm = confusion_matrix(y_test, y_pred)

print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Ship", "Ship"])

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")
plt.show()

# ----- Identifier les images mal classées -----

mal_indices = []

for i in range(len(y_test)):
    if y_test[i].item() != y_pred[i]:
        mal_indices.append(i)

print("Number of incorrect predictions:", len(mal_indices))
print("Incorrect image indices:", mal_indices)

# prédire toujours No Ship
ref_y_pred = np.zeros(len(y_test))

ref_accuracy = accuracy_score(y_test, ref_y_pred)
ref_precision = precision_score(y_test, ref_y_pred, zero_division=0) #eviter erreur de devision par 0
ref_recall = recall_score(y_test, ref_y_pred, zero_division=0)
ref_f1 = f1_score(y_test, ref_y_pred, zero_division=0)

print("Accuracy:", ref_accuracy)
print("Precision:", ref_precision)
print("Rappel:", ref_recall)
print("F1_score:", ref_f1)

# Afficher les 4 premières images mal classées

plt.figure(figsize=(10, 5))

for j in range(min(4, len(mal_indices))):

    i = mal_indices[j]

    # recuperer l'image
    image = X_test[i].permute(1, 2, 0).numpy() #convertir l'image au format attendu par Matplotlib (height, width, channel)

    # label
    actual_label = int(y_test[i].item())
    predicted_label = int(y_pred[i])

    # convertir les labels aux noms des classes
    if actual_label == 1:
      actual_class = "Ship"
    else:
      actual_class = "No Ship"

    if predicted_label == 1:
      predicted_class = "Ship"
    else:
      predicted_class = "No Ship"

    plt.subplot(1, 4, j + 1)
    plt.imshow(image)
    plt.axis("off")
    plt.title(f"Vrai: {actual_class}\nPredite: {predicted_class}")

plt.show()

# choose image number 10 (11th)
i = 10

actual_label = int(y_test[i].item())
predicted_label = int(y_pred[i])

actual_class = "Ship" if actual_label == 1 else "No Ship"
predicted_class = "Ship" if predicted_label == 1 else "No Ship"

image = X_test[i].permute(1, 2, 0).numpy()

plt.figure(figsize=(5, 5))
plt.imshow(image)
plt.axis("off")
plt.title(f"Actual: {actual_class}\nPredicted: {predicted_class}")
plt.show()
