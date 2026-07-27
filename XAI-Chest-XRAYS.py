# Install required libraries -> !pip install -q timm grad-cam scikit-learn matplotlib seaborn

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Unzip the dataset
import os
ZIP_PATH = "/content/drive/MyDrive/ChestXRay2017.zip"
EXTRACT_DIR = "/content/mydata"

### !unzip -q "{ZIP_PATH}" -d "{EXTRACT_DIR}"

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
import timm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve

TRAIN_DIR = os.path.join(EXTRACT_DIR, "chest_xray/train")
TEST_DIR = os.path.join(EXTRACT_DIR, "chest_xray/test")

BATCH_SIZE = 16
LEARNING_RATE = 1e-5
IMAGE_SIZE = (224, 224)
LR_MULTIPLICATIVE_FACTOR = 0.995
EPOCHS = 30

# --- 1. Define Paths to Valid Folders ONLY ---
TRAIN_DIR = os.path.join(EXTRACT_DIR, "chest_xray/train")
TEST_DIR = os.path.join(EXTRACT_DIR, "chest_xray/test")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

test_val_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# --- 2. Load the valid raw datasets ---
raw_train = datasets.ImageFolder(TRAIN_DIR)
raw_test  = datasets.ImageFolder(TEST_DIR)

# --- 3. Combine them into one massive dataset ---
from torch.utils.data import ConcatDataset
full_dataset = ConcatDataset([raw_train, raw_test])

# --- 4. Extract targets for stratified splitting ---
# ConcatDataset doesn't natively expose .targets, so we combine them manually
full_targets = raw_train.targets + raw_test.targets
full_indices = list(range(len(full_dataset)))

# --- 5. The 80 / 10 / 10 Split! ---
# Split 1: 80% Train, 20% Temp (Val + Test)
train_idx, temp_idx, train_targets, temp_targets = train_test_split(
    full_indices, full_targets, test_size=0.20, random_state=42, stratify=full_targets
)

# Split 2: 50% of the 20% Temp -> 10% Val, 10% Test
val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.50, random_state=42, stratify=temp_targets
)

# --- 6. Create PyTorch Subsets ---
train_subset = Subset(full_dataset, train_idx)
val_subset   = Subset(full_dataset, val_idx)
test_subset  = Subset(full_dataset, test_idx)

# --- 7. Apply specific transforms via Wrapper Class ---
class DatasetWithTransform(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.subset)

train_dataset = DatasetWithTransform(train_subset, train_transform)
val_dataset   = DatasetWithTransform(val_subset, test_val_transform)
test_dataset  = DatasetWithTransform(test_subset, test_val_transform)

# --- 8. Create DataLoaders ---
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

print(f"Total Combined Images (Train + Test): {len(full_dataset)}")
print(f"Train samples (80%): {len(train_dataset)}")
print(f"Val samples (10%):   {len(val_dataset)}")
print(f"Test samples (10%):  {len(test_dataset)}")

class ViTPneumoniaClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        # Utilizing DEIT_Base_Patch16_224 as specified by the authors
        self.model = timm.create_model("deit_base_patch16_224", pretrained=True, num_classes=num_classes)

    def forward(self, x):
        return self.model(x)

model = ViTPneumoniaClassifier(num_classes=2).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.MultiplicativeLR(optimizer, lr_lambda=lambda epoch: LR_MULTIPLICATIVE_FACTOR)

# --- EARLY STOPPING & CHECKPOINTING SETUP ---
patience = 2  # Number of epochs to wait for improvement before stopping
epochs_no_improve = 0
best_val_loss = float('inf')
best_model_path = 'best_deit_pneumonia.pth'

history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

for epoch in range(1, EPOCHS + 1):
    # --- Training Phase ---
    model.train()
    running_loss, running_correct, total = 0.0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        running_correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / total
    train_acc = running_correct / total

    # --- Validation Phase ---
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_loss / val_total
    val_acc = val_correct / val_total

    # Step the learning rate scheduler
    scheduler.step()

    # Record history
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    print(f"Epoch [{epoch:02d}/{EPOCHS}] | Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}%")

    # --- EARLY STOPPING & MODEL CHECKPOINTING LOGIC ---
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_no_improve = 0
        # Save the best model weights
        torch.save(model.state_dict(), best_model_path)
        print("  --> Validation loss improved! Saved best model weights.")
    else:
        epochs_no_improve += 1
        print(f"  --> No improvement in validation loss for {epochs_no_improve} epoch(s).")

        if epochs_no_improve >= patience:
            print(f"\n[!] Early stopping triggered at epoch {epoch}. Restoring best weights.")
            break

# --- POST-TRAINING: Load the absolute best weights before testing ---
model.load_state_dict(torch.load(best_model_path))
model.eval()
print("\nTraining complete. Best model loaded and ready for testing/XAI.")

import matplotlib.pyplot as plt

def plot_training_history(history):
    # Set up the figure with two subplots (Loss and Accuracy)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    # --- 1. Loss Curves ---
    ax1.plot(epochs, history["train_loss"], 'bo-', label='Training Loss')
    ax1.plot(epochs, history["val_loss"], 'ro-', label='Validation Loss')
    ax1.set_title('Training and Validation Loss', fontsize=14)
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)

    # --- 2. Accuracy Curves ---
    ax2.plot(epochs, history["train_acc"], 'bo-', label='Training Acc')
    ax2.plot(epochs, history["val_acc"], 'ro-', label='Validation Acc')
    ax2.set_title('Training and Validation Accuracy', fontsize=14)
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()

# Call the function after your training loop is finished
plot_training_history(history)

model.eval()
y_true, y_pred, y_prob = [], [], []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        probs = F.softmax(outputs, dim=1)[:, 1]
        _, preds = torch.max(outputs, 1)

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
        y_prob.extend(probs.cpu().numpy())

y_true, y_pred, y_prob = np.array(y_true), np.array(y_pred), np.array(y_prob)

tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

accuracy = (tp + tn) / (tp + tn + fp + fn)
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
roc_auc = roc_auc_score(y_true, y_prob)

print("==== Test Set Metrics ====")
print(f"Accuracy:    {accuracy * 100:.2f}%")
print(f"Sensitivity: {sensitivity:.3f}")
print(f"Specificity: {specificity:.3f}")
print(f"Precision:   {precision:.3f}")
print(f"F1 Score:    {f1:.3f}")
print(f"ROC AUC:     {roc_auc:.3f}")

# Visualizations
class_names = ['Normal', 'Pneumonia']

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Confusion Matrix
sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names, ax=ax[0])
ax[0].set_xlabel("Predicted Label")
ax[0].set_ylabel("True Label")
ax[0].set_title("Confusion Matrix")

# ROC Curve
fpr, tpr, _ = roc_curve(y_true, y_prob)
ax[1].plot(fpr, tpr, color='darkblue', lw=2, label=f'AUC = {roc_auc:.3f}')
ax[1].plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
ax[1].set_xlabel('False Positive Rate')
ax[1].set_ylabel('True Positive Rate')
ax[1].set_title('ROC Curve')
ax[1].legend(loc="lower right")

plt.tight_layout()
plt.show()

# --- 10. Explainable AI (XAI) Visualization for Research Paper ---
# # XAI Imports
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import cv2

# 1. Define a reshaping function specific to Vision Transformers
# The DeiT model (patch size 16, image size 224) outputs 196 patches (14x14) + 1 CLS token
def reshape_transform(tensor, height=14, width=14):
    # tensor shape is [batch, num_tokens, embedding_dim]
    # We drop the first token (CLS token) and reshape the remaining patches into a 2D grid
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))

    # Rearrange dimensions to match CNN spatial outputs: [batch, channels, height, width]
    result = result.transpose(2, 3).transpose(1, 2)
    return result

# 2. Target the normalization layer of the final transformer block
target_layers = [model.model.blocks[-1].norm1]

# 3. Initialize GradCAM
cam = GradCAM(model=model,
              target_layers=target_layers,
              reshape_transform=reshape_transform)

# 4. Helper function to denormalize images back to displayable RGB format
def denormalize_image(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor.clamp(0, 1)

# 5. Fetch a batch of test images
model.eval()
data_iter = iter(test_loader)
images, labels = next(data_iter)
images, labels = images.to(DEVICE), labels.to(DEVICE)

# 6. Generate predictions for the batch
with torch.no_grad():
    outputs = model(images)
    _, preds = torch.max(outputs, 1)

# 7. Setup Publication-Ready Plotting
num_images_to_show = 4 # Adjust this to show more/less images in your paper
fig, axes = plt.subplots(num_images_to_show, 3, figsize=(12, 4 * num_images_to_show))
fig.suptitle("Vision Transformer (DeiT) Explainability via Grad-CAM", fontsize=16, fontweight='bold', y=1.02)

for i in range(num_images_to_show):
    input_tensor = images[i].unsqueeze(0)
    true_label_str = class_names[labels[i].item()]
    pred_label_str = class_names[preds[i].item()]

    # Generate the CAM for the true class
    target = [ClassifierOutputTarget(labels[i].item())]
    grayscale_cam = cam(input_tensor=input_tensor, targets=target)[0, :]

    # Format the original image
    img_denorm = denormalize_image(images[i].cpu().clone())
    img_np = img_denorm.permute(1, 2, 0).numpy()

    # Create the superimposed heatmap
    cam_image = show_cam_on_image(img_np, grayscale_cam, use_rgb=True, colormap=cv2.COLORMAP_JET)

    # A. Plot Original Image
    axes[i, 0].imshow(img_np)
    axes[i, 0].set_title(f"True: {true_label_str} | Pred: {pred_label_str}")
    axes[i, 0].axis('off')

    # B. Plot Raw Heatmap
    axes[i, 1].imshow(grayscale_cam, cmap='jet')
    axes[i, 1].set_title("Attention Heatmap")
    axes[i, 1].axis('off')

    # C. Plot Superimposed Image
    axes[i, 2].imshow(cam_image)
    axes[i, 2].set_title("XAI Overlay")
    axes[i, 2].axis('off')

plt.tight_layout()
plt.show()

import numpy as np
import torch
import matplotlib.pyplot as plt

class AttentionRollout:
    def __init__(self, model, attention_layer_name='attn_drop', discard_ratio=0.9):
        self.model = model
        self.discard_ratio = discard_ratio
        self.attentions = []

        # Register hooks to extract attention maps from all layers
        for name, module in self.model.named_modules():
            if attention_layer_name in name:
                module.register_forward_hook(self.get_attention)

    def get_attention(self, module, input, output):
        # The output of the attention dropout layer is the attention matrix
        self.attentions.append(output.cpu().detach())

    def __call__(self, input_tensor):
        self.attentions = [] # Clear previous attentions
        with torch.no_grad():
            _ = self.model(input_tensor)

        return self.compute_rollout()

    def compute_rollout(self):
        # Get attention matrices for the batch (assuming batch size of 1 for simplicity)
        # Shape of each layer's attention: [batch, heads, sequence_len, sequence_len]
        result = torch.eye(self.attentions[0].size(-1)) # Initialize Identity matrix

        with torch.no_grad():
            for attention in self.attentions:
                # Average attention across all attention heads
                attention_heads_fused = attention.mean(axis=1)

                # To account for residual connections, add Identity matrix
                I = torch.eye(attention_heads_fused.size(-1))
                a = (attention_heads_fused + I) / 2

                # Normalize row-wise
                a = a / a.sum(dim=-1, keepdim=True)

                # Multiply attentions recursively
                result = torch.matmul(a, result)

        # Look at the attention from the Class Token (index 0) to all other image patches (index 1 to end)
        # Drop the first row/column representing the CLS token itself
        mask = result[0, 0, 1:]

        # In case of multiple batches, just take the first one

        # Apply discarding (to remove noise and focus on top important patches)
        flat = mask.flatten()
        weights, indices = torch.sort(flat, descending=True)
        # Keep top (1 - discard_ratio) of the attention weights
        threshold_idx = int(len(flat) * (1 - self.discard_ratio))
        threshold = weights[threshold_idx]
        mask[mask < threshold] = 0

        # Normalize the mask to [0, 1] range
        mask = (mask - mask.min()) / (mask.max() - mask.min())

        # Reshape the 196 patches back to a 14x14 grid
        width = int(mask.size(0)**0.5)
        mask = mask.reshape(width, width).numpy()

        return mask

# 1. Helper function to denormalize images back to displayable RGB format
def denormalize_image(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor.clamp(0, 1)

# 2. Disable Fused Attention to expose matrices
for module in model.modules():
    if hasattr(module, 'fused_attn'):
        module.fused_attn = False

# 3. Initialize Attention Rollout
rollout = AttentionRollout(model, attention_layer_name='attn_drop', discard_ratio=0.9)

# 4. Fetch a batch of test images
model.eval()
data_iter = iter(test_loader)
images, labels = next(data_iter)
images, labels = images.to(DEVICE), labels.to(DEVICE)# 5. Setup Publication-Ready Plotting
num_images_to_show = 4 # Adjust to show more/less
class_names = ['Normal', 'Pneumonia']
fig, axes = plt.subplots(num_images_to_show, 3, figsize=(12, 4 * num_images_to_show))
fig.suptitle("Native Transformer XAI: Attention Rollout", fontsize=16, fontweight='bold', y=1.02)

for i in range(num_images_to_show):
    input_tensor = images[i].unsqueeze(0).to(DEVICE)
    true_label_str = class_names[labels[i].item()]
    pred_label_str = class_names[preds[i].item()]

    # Compute the Attention Rollout Mask
    mask = rollout(input_tensor)

    # Resize the 14x14 mask to 224x224 (Original Image Size)
    mask_resized = cv2.resize(mask, (images.size(-1), images.size(-2)))

    # Format the original image
    img_denorm = denormalize_image(images[i].cpu().clone())
    img_np = img_denorm.permute(1, 2, 0).numpy()

    # Apply colormap to the mask
    heatmap = cv2.applyColorMap(np.uint8(255 * mask_resized), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255

    # Create the superimposed image
    cam_image = heatmap + np.float32(img_np)
    cam_image = cam_image / np.max(cam_image)

    # A. Plot Original Image
    axes[i, 0].imshow(img_np)
    axes[i, 0].set_title(f"True: {true_label_str} | Pred: {pred_label_str}")
    axes[i, 0].axis('off')

    # B. Plot Raw Rollout Mask
    axes[i, 1].imshow(mask_resized, cmap='jet')
    axes[i, 1].set_title("Rollout Mask (All Layers)")
    axes[i, 1].axis('off')

    # C. Plot Superimposed Image
    axes[i, 2].imshow(cam_image)
    axes[i, 2].set_title("Rollout Overlay")
    axes[i, 2].axis('off')

plt.tight_layout()
plt.show()

from PIL import Image
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import cv2

def predict_and_explain_new_image(image_path, model, cam_object):
    # 1. Load the new image and apply the same transformations used during testing
    img = Image.open(image_path).convert('RGB')
    input_tensor = test_val_transform(img).unsqueeze(0).to(DEVICE)

    # 2. Get the model's prediction
    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, preds = torch.max(probs, 1)

    pred_label_str = class_names[preds.item()]
    conf_score = confidence.item() * 100

    print(f"Prediction: {pred_label_str} (Confidence: {conf_score:.2f}%)")

    # 3. Generate Grad-CAM for the predicted class
    target = [ClassifierOutputTarget(preds.item())]
    grayscale_cam = cam_object(input_tensor=input_tensor, targets=target)[0, :]

    # 4. Denormalize the original image so it looks normal for display
    img_denorm = denormalize_image(input_tensor.squeeze(0).cpu().clone())
    img_np = img_denorm.permute(1, 2, 0).numpy()

    # 5. Create the Superimposed XAI Image
    cam_image = show_cam_on_image(img_np, grayscale_cam, use_rgb=True, colormap=cv2.COLORMAP_JET)

    # 6. Plotting
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"XAI Analysis for New Input -> Predicted: {pred_label_str}", fontsize=16, fontweight='bold')

    axes[0].imshow(img_np)
    axes[0].set_title("Original Input X-Ray")
    axes[0].axis('off')

    axes[1].imshow(grayscale_cam, cmap='jet')
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis('off')

    axes[2].imshow(cam_image)
    axes[2].set_title("XAI Overlay")
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()

# --- HOW TO USE IT ---
# Just pass the path of your new image file here:
predict_and_explain_new_image('/content/person1_virus_12.jpeg', model, cam)

