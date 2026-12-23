import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from datasets import load_dataset
import re
import matplotlib.pyplot as plt
# Siamese network architecture for code similarity
from transformers import AutoTokenizer, AutoModel

class CodeBERTEmbedder:
    def __init__(self, device=None):
        """
        Initialize CodeBERT model for embedding generation
        """
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device} - {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

        # Load models
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
        self.model = AutoModel.from_pretrained("microsoft/codebert-base")
        self.model = self.model.to(self.device)

    def create_embeddings(self, code_blocks, batch_size=32):
        print(f"Creating embeddings for {len(code_blocks)} code blocks")
        embeddings = []

        # Process code blocks in batches
        for i in range(0, len(code_blocks), batch_size):
            batch = code_blocks[i:i + batch_size]
            print(f"Processing batch {i // batch_size + 1}/{(len(code_blocks) + batch_size - 1) // batch_size}")
            tokens = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)

            # Print token statistics
            print(f"Token shapes: {tokens['input_ids'].shape}, Max token length: {tokens['input_ids'].size(1)}")

            # Move input tensors to device
            input_ids = tokens['input_ids'].to(self.device)
            attention_mask = tokens['attention_mask'].to(self.device)

            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                print(f"Embedding batch shape: {batch_embeddings.shape}")
                embeddings.extend(batch_embeddings)

        print(f"Created {len(embeddings)} embeddings with shape {embeddings[0].shape}")
        return embeddings

class CodeSiameseNetwork(nn.Module):
    def __init__(self, input_dim=768, pid_dim=20, hidden_dim=256):
        super(CodeSiameseNetwork, self).__init__()

        # Total input dimension includes CodeBERT embedding + PID features
        total_input_dim = input_dim + pid_dim

        # Shared encoder network
        self.encoder = nn.Sequential(
            nn.Linear(total_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Similarity classifier network
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),  # Takes concatenated features
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        # Pass both inputs through the same encoder
        encoded_x1 = self.encoder(x1)
        encoded_x2 = self.encoder(x2)

        # Calculate similarity features
        abs_difference = torch.abs(encoded_x1 - encoded_x2)
        product = encoded_x1 * encoded_x2

        # Combine features
        combined = torch.cat([abs_difference, product], dim=1)

        # Final similarity score
        similarity = self.classifier(combined)
        return similarity


# Function to convert PID to feature vector (reusing your approach)
def get_pid_vector(pid):
    pid_vector = np.zeros(20)
    pid_binary = format(pid, '020b')
    for j in range(20):
        pid_vector[j] = int(pid_binary[j])
    return pid_vector


# Dataset for function pairs with Siamese architecture
class SiameseFunctionDataset(Dataset):
    def __init__(self, dataset_split, embedder, max_samples=None, cache_dir=None):
        self.samples = []

        # Create cache directory if specified
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            cache_file = os.path.join(cache_dir, f"siamese_{dataset_split}_{max_samples}.pt")

            if os.path.exists(cache_file):
                print(f"Loading cached embeddings from {cache_file}")
                self.samples = torch.load(cache_file)
                print(f"Loaded {len(self.samples)} samples from cache")
                return

        # Load dataset
        print(f"Loading {dataset_split} dataset...")
        dataset = load_dataset("google/code_x_glue_cc_clone_detection_big_clone_bench")[dataset_split]
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        print(f"Processing {len(dataset)} samples...")
        for idx, item in enumerate(dataset):
            if idx % 50 == 0:
                print(f"Processing sample {idx}/{len(dataset)}")

            # Get whole function embeddings instead of extracting blocks
            embedding1 = embedder.create_embeddings([item['func1']])[0]
            embedding2 = embedder.create_embeddings([item['func2']])[0]

            # Get PID vectors
            pid1_vector = get_pid_vector(item['id1'])
            pid2_vector = get_pid_vector(item['id2'])

            # Combine embeddings with PID features
            combined1 = np.concatenate([embedding1, pid1_vector])
            combined2 = np.concatenate([embedding2, pid2_vector])

            self.samples.append({
                'embedding1': combined1,
                'embedding2': combined2,
                'id1': item['id1'],
                'id2': item['id2'],
                'label': 1 if item['label'] else 0
            })

        print(f"Created {len(self.samples)} samples")

        # Cache embeddings if cache directory is specified
        if cache_dir:
            print(f"Caching embeddings to {cache_file}")
            torch.save(self.samples, cache_file)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        return {
            'embedding1': torch.tensor(item['embedding1'], dtype=torch.float),
            'embedding2': torch.tensor(item['embedding2'], dtype=torch.float),
            'label': torch.tensor([item['label']], dtype=torch.float)
        }


# Training function for Siamese network
def train_siamese_model(model, train_loader, val_loader, device, num_epochs=50, patience=5):
    print(f"Starting Siamese model training with max {num_epochs} epochs")
    print(f"Model architecture:\n{model}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Tracking metrics
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []
    best_val_accuracy = 0
    best_model_state = None
    patience_counter = 0

    start_time = time.time()

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        epoch_train_loss = 0.0
        train_preds = []
        train_labels = []

        for batch in train_loader:
            embedding1 = batch['embedding1'].to(device)
            embedding2 = batch['embedding2'].to(device)
            labels = batch['label'].to(device)

            optimizer.zero_grad()
            outputs = model(embedding1, embedding2)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_train_loss += loss.item()
            predicted = (outputs > 0.5).float()

            train_preds.extend(predicted.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())

        train_loss = epoch_train_loss / len(train_loader)
        train_accuracy = accuracy_score(np.array(train_labels), np.array(train_preds))
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy * 100)

        # Validation phase
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_labels = []

        with torch.no_grad():
            for batch in val_loader:
                embedding1 = batch['embedding1'].to(device)
                embedding2 = batch['embedding2'].to(device)
                labels = batch['label'].to(device)

                outputs = model(embedding1, embedding2)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                predicted = (outputs > 0.5).float()

                val_preds.extend(predicted.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        val_loss = val_loss / len(val_loader)
        val_accuracy = accuracy_score(np.array(val_labels), np.array(val_preds))
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy * 100)

        # Print metrics
        print(f'Epoch {epoch + 1}/{num_epochs}, '
              f'Train Loss: {train_loss:.4f}, '
              f'Train Acc: {train_accuracy * 100:.2f}%, '
              f'Val Loss: {val_loss:.4f}, '
              f'Val Acc: {val_accuracy * 100:.2f}%')

        # Update best validation accuracy and save model
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= patience:
            print(f"Early stopping triggered after {epoch + 1} epochs")
            break

    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")
    print(f"Best validation accuracy: {best_val_accuracy * 100:.2f}%")

    # Load best model
    if best_model_state:
        model.load_state_dict(best_model_state)

    # Plotting code - reuse your existing plotting code for training/validation metrics
    plt.figure(figsize=(12, 5))

    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)

    # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Training Accuracy')
    plt.plot(val_accuracies, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('siamese_training_metrics.png')
    plt.close()

    return model


# Function to evaluate the Siamese model
def evaluate_siamese_model(model, test_loader, device):
    print("\n=== EVALUATING SIAMESE MODEL ===")
    model.eval()

    all_probs = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            embedding1 = batch['embedding1'].to(device)
            embedding2 = batch['embedding2'].to(device)
            labels = batch['label'].to(device)

            outputs = model(embedding1, embedding2)
            probs = outputs.cpu().numpy()
            preds = (outputs > 0.5).float().cpu().numpy()

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    # Convert to numpy arrays
    all_probs = np.array(all_probs).flatten()
    all_preds = np.array(all_preds).flatten()
    all_labels = np.array(all_labels).flatten()

    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)

    print("\n--- TEST RESULTS ---")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    # Calculate ROC curve and AUC
    fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)

    # Plot ROC curve (reuse your existing plotting code)
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig('siamese_roc_curve.png')
    plt.close()

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }


# Prediction function for Siamese network
def predict_siamese_similarity(model, embedder, code1, code2, pid1, pid2, device):
    print("\n--- SIAMESE SIMILARITY PREDICTION ---")
    print(f"Code 1 (PID {pid1}): {code1[:100]}..." if len(code1) > 100 else code1)
    print(f"Code 2 (PID {pid2}): {code2[:100]}..." if len(code2) > 100 else code2)

    # Create embeddings
    print("Creating embeddings...")
    embedding1 = embedder.create_embeddings([code1])[0]
    embedding2 = embedder.create_embeddings([code2])[0]

    # Get PID vectors
    pid1_vector = get_pid_vector(pid1)
    pid2_vector = get_pid_vector(pid2)

    # Combine embeddings with PID features
    combined1 = np.concatenate([embedding1, pid1_vector])
    combined2 = np.concatenate([embedding2, pid2_vector])

    # Convert to tensors
    tensor1 = torch.FloatTensor(combined1).unsqueeze(0).to(device)
    tensor2 = torch.FloatTensor(combined2).unsqueeze(0).to(device)

    # Predict similarity
    model.eval()
    with torch.no_grad():
        similarity = model(tensor1, tensor2).item()

    print(f"Predicted similarity score: {similarity:.4f}")
    print(f"Similar: {'Yes' if similarity > 0.5 else 'No'} (threshold: 0.5)")

    return similarity


# Updated pipeline function for Siamese network approach
def siamese_pipeline(max_samples=1000, batch_size=32, num_epochs=50, cache_dir="siamese_cache"):
    print("\n=== STARTING SIAMESE CODE SIMILARITY PIPELINE ===")
    print(f"Parameters: max_samples={max_samples}, batch_size={batch_size}, num_epochs={num_epochs}")

    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} - {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # Initialize CodeBERT embedder (reuse your existing embedder)
    print("\n--- INITIALIZING CODEBERT EMBEDDER ---")
    embedder = CodeBERTEmbedder(device)

    # Create datasets
    print("\n--- PREPARING SIAMESE DATASETS ---")
    os.makedirs(cache_dir, exist_ok=True)

    train_dataset = SiameseFunctionDataset('train', embedder, max_samples=max_samples, cache_dir=cache_dir)
    val_dataset = SiameseFunctionDataset('validation', embedder, max_samples=max_samples // 5, cache_dir=cache_dir)
    test_dataset = SiameseFunctionDataset('test', embedder, max_samples=max_samples // 5, cache_dir=cache_dir)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print(f"Created data loaders: {len(train_loader)} train batches, "
          f"{len(val_loader)} validation batches, {len(test_loader)} test batches")

    # Initialize the model
    print("\n--- INITIALIZING SIAMESE MODEL ---")
    embedding_dim = 768  # CodeBERT embedding dimension
    siamese_model = CodeSiameseNetwork(input_dim=embedding_dim).to(device)

    # Train the model
    print("\n--- TRAINING SIAMESE MODEL ---")
    trained_model = train_siamese_model(siamese_model, train_loader, val_loader, device, num_epochs)

    # Evaluate the model
    print("\n--- EVALUATING SIAMESE MODEL ---")
    metrics = evaluate_siamese_model(trained_model, test_loader, device)

    # Save the model
    torch.save({
        'model_state_dict': trained_model.state_dict(),
        'embedding_dim': embedding_dim,
    }, "siamese_model.pt")
    print("Model saved to siamese_model.pt")

    print("\n=== SIAMESE PIPELINE COMPLETE ===")
    return trained_model, embedder, metrics

class CodeSimilarityDataset(Dataset):
    def __init__(self, dataset_split, max_samples=None):
        """
        Custom PyTorch Dataset for the BigCloneBench code similarity dataset

        Args:
            dataset_split: 'train', 'validation', or 'test'
            max_samples: Maximum number of samples to use (None for all)
        """
        dataset = load_dataset("google/code_x_glue_cc_clone_detection_big_clone_bench")[dataset_split]
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        self.samples = dataset

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        return {
            'func1': item['func1'],
            'func2': item['func2'],
            'id1': item['id1'],
            'id2': item['id2'],
            'label': 1 if item['label'] else 0
        }

# Updated main function
if __name__ == "__main__":
    # Print PyTorch and CUDA information
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")

    # Run the Siamese pipeline instead of the original pipeline
    # Adjust sample sizes based on your resources
    model, embedder, metrics = siamese_pipeline(max_samples=500, batch_size=64, num_epochs=20)

    # Test on some custom examples
    test_dataset = CodeSimilarityDataset('test', max_samples=3)
    custom_examples = []

    for i in range(min(3, len(test_dataset))):
        example = test_dataset[i]
        similarity = predict_siamese_similarity(
            model,
            embedder,
            example['func1'],
            example['func2'],
            example['id1'],
            example['id2'],
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        predicted_label = 1 if similarity > 0.5 else 0
        print(f"Example {i + 1}: Similarity = {similarity:.4f}, "
              f"Predicted = {predicted_label}, Expected = {example['label']}, "
              f"Match = {predicted_label == example['label']}")