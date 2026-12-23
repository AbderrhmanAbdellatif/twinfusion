import ast
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import AutoTokenizer, RobertaForSequenceClassification
from sklearn.model_selection import train_test_split
from datasets import load_dataset
import re
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc


class CodeSimilarityDataset(Dataset):
    def __init__(self, dataset_split, max_samples=None):
        """
        Custom PyTorch Dataset for the BigCloneBench code similarity dataset
        Loads the raw data. Tokenization happens later in TokenizedCodeSimilarityDataset.

        Args:
            dataset_split: 'train', 'validation', or 'test'
            max_samples: Maximum number of samples to use (None for all)
        """
        # Load the dataset split from Hugging Face datasets
        dataset = load_dataset("google/code_x_glue_cc_clone_detection_big_clone_bench")[dataset_split]

        # If max_samples is specified, select a subset
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        self.samples = dataset

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Returns a raw sample item (function code and metadata).
        Tokenization is done in the next stage.
        """
        item = self.samples[idx]
        return {
            'func1': item['func1'],
            'func2': item['func2'],
            'id1': item['id1'],
            'id2': item['id2'],
            'label': 1 if item['label'] else 0  # Ensure label is 0 or 1
        }


class TokenizedCodeSimilarityDataset(Dataset):
    def __init__(self, raw_samples, tokenizer, max_length=512):
        """
        Dataset that takes raw samples and tokenizes them.

        Args:
            raw_samples: A list of raw dataset items from CodeSimilarityDataset
            tokenizer: The Hugging Face tokenizer
            max_length: Maximum token length for padding/truncation
        """
        self.raw_samples = raw_samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.raw_samples)

    def __getitem__(self, idx):
        item = self.raw_samples[idx]

        # Tokenize the pair of functions
        # The tokenizer automatically handles special tokens like [CLS], [SEP], [PAD]
        tokenized_input = self.tokenizer(
            item['func1'],
            item['func2'],
            padding="max_length",  # Pad to max_length
            truncation=True,       # Truncate if longer than max_length
            max_length=self.max_length,
            return_tensors="pt"    # Return PyTorch tensors
        )

        # Squeeze the potential batch dimension added by return_tensors="pt" when tokenizing a single item
        input_ids = tokenized_input['input_ids'].squeeze(0)
        attention_mask = tokenized_input['attention_mask'].squeeze(0)
        # Use float type for labels when using BCEWithLogitsLoss
        label = torch.tensor(item['label'], dtype=torch.float)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': label  # Use 'labels' key as expected by HF models for loss calculation
        }

# The extract_code_blocks function is not directly used in the training pipeline
# for RobertaForSequenceClassification, but keeping it as it was in the original code.
def extract_code_blocks(java_code):
    """
    Extracts code blocks (like if, else, for, while, try, catch blocks) from a Java method.
    Note: This function is not used in the main training loop with HF RobertaForSequenceClassification.
    """

    # Helper function to remove Java comments
    def remove_comments(code):
        # Remove multi-line comments
        code = re.sub(r'/\*.*?\*/', '', code, flags=re.DOTALL)
        # Remove single-line comments
        code = re.sub(r'//.*', '', code)
        return code

    cleaned_code = remove_comments(java_code)
    blocks = []

    # Patterns for different block types along with whether they have a condition in parentheses
    block_patterns = [
        {'keywords': ['if', 'for', 'while', 'catch'], 'has_condition': True},
        {'keywords': ['else', 'try', 'finally', 'do'], 'has_condition': False}
    ]

    # Convert cleaned_code to a list of characters for easier access
    code_len = len(cleaned_code)
    code = list(cleaned_code)

    # Look for each keyword in the cleaned code
    for pattern in block_patterns:
        has_condition = pattern['has_condition']
        for keyword in pattern['keywords']:
            start = 0
            while True:
                # Find the keyword occurrence
                idx = cleaned_code.find(keyword, start)
                if idx == -1:
                    break
                # Check if it's a whole word to avoid partial matches
                if (idx > 0 and re.search(r'[a-zA-Z0-9_]', cleaned_code[idx - 1])) or \
                        (idx + len(keyword) < code_len and re.search(r'[a-zA-Z0-9_]',
                                                                     cleaned_code[idx + len(keyword)])):
                    start = idx + 1
                    continue
                start_pos = idx
                current_pos = idx + len(keyword)

                # Skip whitespace
                while current_pos < code_len and code[current_pos].isspace():
                    current_pos += 1

                # For blocks with conditions (like if, for), find the parentheses
                if has_condition:
                    if current_pos >= code_len or code[current_pos] != '(':
                        start = current_pos
                        continue
                    # Find matching closing parenthesis
                    paren_depth = 1
                    current_pos += 1
                    while current_pos < code_len and paren_depth > 0:
                        if code[current_pos] == '(':
                            paren_depth += 1
                        elif code[current_pos] == ')':
                            paren_depth -= 1
                        current_pos += 1
                    if paren_depth != 0:
                        start = current_pos
                        continue
                    # Skip whitespace after closing parenthesis
                    while current_pos < code_len and code[current_pos].isspace():
                        current_pos += 1

                # Check for opening brace
                if current_pos >= code_len or code[current_pos] != '{':
                    start = current_pos
                    continue
                brace_start = current_pos
                brace_depth = 1
                current_pos += 1

                # Find matching closing brace
                while current_pos < code_len and brace_depth > 0:
                    if code[current_pos] == '{':
                        brace_depth += 1
                    elif code[current_pos] == '}':
                        brace_depth -= 1
                    current_pos += 1

                if brace_depth == 0:
                    block_end = current_pos
                    block = cleaned_code[start_pos:block_end]
                    blocks.append(block)
                    start = block_end
                else:
                    start = current_pos
    return blocks

# CodeBERTEmbedder and related functions (like add_pid_features, process_dataset_batch)
# are no longer used in the main training/testing pipeline with RobertaForSequenceClassification
# as the HF model handles tokenization and embedding internally.


def train_model(model, train_loader, val_loader, device, num_epochs=50):
    print(f"Starting model training with {num_epochs} epochs")
    print(f"Model architecture:\n{model}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")

    # RobertaForSequenceClassification with num_labels=1 outputs raw logits.
    # BCEWithLogitsLoss is recommended in this case as it combines Sigmoid and BCELoss
    # for numerical stability.
    criterion = nn.BCEWithLogitsLoss()
    # Use AdamW, which is commonly used with Transformer models
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, eps=1e-6, weight_decay=0.0)

    # Initialize lists to track metrics
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []
    best_val_accuracy = 0

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        epoch_train_loss = 0.0
        correct = 0
        total = 0

        for batch in train_loader:
            # Move batch tensors to device. 'labels' is moved separately or handled after model output.
            # The keys in the batch dictionary ('input_ids', 'attention_mask')
            # match the expected arguments of the RobertaForSequenceClassification forward method.
            inputs = {key: value.to(device) for key, value in batch.items() if key != 'labels'}
            labels = batch['labels'].to(device).unsqueeze(1) # Ensure labels are float and correct shape [batch_size, 1]

            optimizer.zero_grad()

            # Forward pass: pass the tokenized inputs to the model
            # The model will handle the embedding, pooling ([CLS] token), and final linear layer
            outputs = model(**inputs) # outputs is a dictionary-like object

            # Get the raw logits for the classification task
            logits = outputs.logits # Shape: [batch_size, num_labels]

            # Calculate loss using BCEWithLogitsLoss
            loss = criterion(logits, labels)

            # Backpropagation and optimization
            loss.backward()
            optimizer.step()

            epoch_train_loss += loss.item()

            # Calculate accuracy for this batch
            # Apply sigmoid to logits to get probabilities, then threshold at 0.5
            predicted_probs = torch.sigmoid(logits)
            predicted = (predicted_probs > 0.5).float() # predicted shape: [batch_size, 1]

            total += labels.size(0) # Add batch size to total
            # Compare predicted labels with true labels and sum correct predictions
            correct += (predicted == labels).sum().item()

        # Calculate average epoch metrics
        train_loss = epoch_train_loss / len(train_loader)
        train_accuracy = 100 * correct / total
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)

        # Validation phase
        model.eval() # Set model to evaluation mode
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad(): # Disable gradient calculation for validation
            for batch in val_loader:
                inputs = {key: value.to(device) for key, value in batch.items() if key != 'labels'}
                labels = batch['labels'].to(device).unsqueeze(1)

                outputs = model(**inputs)
                logits = outputs.logits

                loss = criterion(logits, labels)
                val_loss += loss.item()

                predicted_probs = torch.sigmoid(logits)
                predicted = (predicted_probs > 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        # Calculate average validation metrics
        val_accuracy = 100 * correct / total
        val_loss = val_loss / len(val_loader)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        # Update best validation accuracy
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy

        # Print epoch results
        print(f'Epoch {epoch + 1}/{num_epochs}, '
              f'Train Loss: {train_loss:.4f}, '
              f'Train Acc: {train_accuracy:.2f}%, '
              f'Val Loss: {val_loss:.4f}, '
              f'Val Acc: {val_accuracy:.2f}%')

    # Plotting code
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
    # Save the plots with different names to avoid overwriting
    plt.savefig('training_metrics_roberta.png')
    plt.close()

    print(f"Training complete. Best validation accuracy: {best_val_accuracy:.2f}%")
    return model


def full_pipeline(max_samples=1000, batch_size=32, num_epochs=50):
    print("\n=== STARTING CODE SIMILARITY PIPELINE (RoBERTa Classification) ===")
    print(f"Parameters: max_samples={max_samples}, batch_size={batch_size}, num_epochs={num_epochs}")

    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} - {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")

    # Initialize CodeBERT tokenizer
    # The tokenizer determines the vocabulary and maximum sequence length
    print("\n--- INITIALIZING CODEBERT TOKENIZER ---")
    tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
    max_length = tokenizer.model_max_length # CodeBERT has a max length of 512

    # Load the raw training dataset
    print("\n--- LOADING RAW DATASET ---")
    full_train_raw_dataset = CodeSimilarityDataset('train', max_samples=max_samples)
    print(f"Loaded {len(full_train_raw_dataset)} raw samples for training/validation")

    # Split the raw dataset indices into train and validation sets
    # This ensures we get a proper split before tokenization
    train_indices, val_indices = train_test_split(
        range(len(full_train_raw_dataset)),
        test_size=0.2, # Use 20% of the loaded data for validation
        random_state=42,
        # Stratify by label to maintain the ratio of similar/non-similar pairs in splits
        stratify=[full_train_raw_dataset[i]['label'] for i in range(len(full_train_raw_dataset))]
    )

    # Get the actual raw samples for train and validation based on indices
    train_raw_samples = [full_train_raw_dataset[i] for i in train_indices]
    val_raw_samples = [full_train_raw_dataset[i] for i in val_indices]

    print(f"Train set size (after split): {len(train_raw_samples)} samples")
    print(f"Validation set size (after split): {len(val_raw_samples)} samples")

    # Create tokenized datasets using the split raw samples
    train_dataset = TokenizedCodeSimilarityDataset(train_raw_samples, tokenizer, max_length)
    val_dataset = TokenizedCodeSimilarityDataset(val_raw_samples, tokenizer, max_length)

    # Create DataLoaders for the tokenized datasets
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4, # Adjust based on your system capabilities
        pin_memory=True if torch.cuda.is_available() else False # Pin memory if using GPU
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False, # No need to shuffle validation data
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )

    print(f"Created Train DataLoader with {len(train_loader)} batches")
    print(f"Created Val DataLoader with {len(val_loader)} batches")


    # Initialize RobertaForSequenceClassification model
    # num_labels=1 is used for binary classification with a sigmoid output (handled by BCEWithLogitsLoss)
    num_labels = 1
    print(f"\n--- INITIALIZING RobertaForSequenceClassification MODEL ---")
    model = RobertaForSequenceClassification.from_pretrained("microsoft/codebert-base", num_labels=num_labels).to(device)


    print("\n--- TRAINING MODEL ---")
    trained_model = train_model(model, train_loader, val_loader, device, num_epochs)

    print("\n=== PIPELINE COMPLETE ===")
    # Return the trained model and the tokenizer
    return trained_model, tokenizer

# Test the model on a separate test set
def test_model(model, tokenizer, test_samples=200, batch_size=32):
    """
    Test the RobertaForSequenceClassification model on a separate test set and report metrics.

    Args:
        model: The trained RobertaForSequenceClassification model.
        tokenizer: The tokenizer used for the model.
        test_samples: Maximum number of test samples to use.
        batch_size: Batch size for testing.

    Returns:
        A dictionary containing test metrics.
    """
    print("\n=== TESTING RobertaForSequenceClassification MODEL ===")
    device = next(model.parameters()).device # Get the device the model is on
    max_length = tokenizer.model_max_length

    # Load the raw test dataset
    raw_test_dataset = CodeSimilarityDataset('test', max_samples=test_samples)
    print(f"Loaded {len(raw_test_dataset)} raw test samples")

    # Create a tokenized test dataset from the raw samples
    test_dataset = TokenizedCodeSimilarityDataset(raw_test_dataset.samples, tokenizer, max_length) # Use .samples to pass the list of items

    # Create DataLoader for the tokenized test dataset
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False, # No need to shuffle test data
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )

    print(f"Created Test DataLoader with {len(test_loader)} batches")

    # Evaluate the model
    model.eval() # Set model to evaluation mode
    all_preds = []     # To store binary predictions (0 or 1)
    all_labels = []    # To store true labels
    all_probs = []     # To store prediction probabilities (0 to 1)

    with torch.no_grad(): # Disable gradient calculation for evaluation
        for batch in test_loader:
            # Move batch tensors to device
            inputs = {key: value.to(device) for key, value in batch.items() if key != 'labels'}
            labels = batch['labels'].to(device)

            # Forward pass
            outputs = model(**inputs)
            logits = outputs.logits # Get raw logits

            # Get prediction probabilities by applying sigmoid
            predicted_probs = torch.sigmoid(logits).squeeze(1) # Apply sigmoid and remove the last dimension [batch_size, 1] -> [batch_size]

            # Get binary predictions by thresholding probabilities at 0.5
            predicted = (predicted_probs > 0.5).float()

            # Collect results (move to CPU and convert to numpy)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(predicted_probs.cpu().numpy())


    # Convert collected lists to numpy arrays for metric calculation
    all_preds = np.array(all_preds).flatten()
    all_labels = np.array(all_labels).flatten()
    all_probs = np.array(all_probs).flatten()

    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    # Use zero_division=0 to handle cases where precision/recall denominator is zero
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    conf_matrix = confusion_matrix(all_labels, all_preds)

    print("\n--- TEST RESULTS ---")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Confusion Matrix:\n{conf_matrix}")

    # Plot ROC curve
    # Calculate ROC curve points (False Positive Rate, True Positive Rate) and thresholds
    fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
    # Calculate Area Under the ROC Curve (AUC)
    roc_auc = auc(fpr, tpr)

    # Plotting
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') # Diagonal random guess line
    plt.xlim([0.0, 1.0]) # Set plot limits for x-axis
    plt.ylim([0.0, 1.05]) # Set plot limits for y-axis (slightly above 1.0 for clarity)
    plt.xlabel('False Positive Rate') # Label x-axis
    plt.ylabel('True Positive Rate')  # Label y-axis
    plt.title('Receiver Operating Characteristic (ROC)') # Set plot title
    plt.legend(loc="lower right") # Display legend in the lower right corner
    # Save the plot with a different name
    plt.savefig('roc_curve_roberta.png')
    plt.close() # Close the plot figure

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': conf_matrix,
        'roc_auc': roc_auc
    }


def test_with_different_thresholds(model, test_loader, threshold_range=None):
    """
    Test the RobertaForSequenceClassification model with different classification thresholds
    on a given DataLoader.

    Args:
        model: The trained model.
        test_loader: DataLoader for the test data (should provide tokenized inputs).
        threshold_range: Optional numpy array or list of thresholds to test.

    Returns:
        A list of dictionaries, each containing metrics for a specific threshold.
    """
    print("\n=== TESTING WITH DIFFERENT THRESHOLDS (RoBERTa) ===")
    # Default threshold range from 0.1 to 0.9 with step 0.1
    if threshold_range is None:
        threshold_range = np.arange(0.1, 1.0, 0.1)

    device = next(model.parameters()).device # Get the device the model is on
    model.eval() # Set model to evaluation mode

    results = [] # List to store results for each threshold

    # Get all prediction probabilities and true labels from the test set
    all_probs = []
    all_labels = []

    with torch.no_grad(): # Disable gradient calculation
        for batch in test_loader:
            inputs = {key: value.to(device) for key, value in batch.items() if key != 'labels'}
            labels = batch['labels'].to(device)

            outputs = model(**inputs)
            logits = outputs.logits
            # Get probabilities by applying sigmoid and flatten
            probs = torch.sigmoid(logits).squeeze(1)

            # Collect probabilities and labels (move to CPU and convert to numpy)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Convert collected lists to numpy arrays
    all_probs = np.array(all_probs).flatten()
    all_labels = np.array(all_labels).flatten()

    # Calculate metrics for each threshold in the range
    for threshold in threshold_range:
        # Get binary predictions based on the current threshold
        predicted = (all_probs > threshold).astype(float)

        # Calculate metrics
        accuracy = accuracy_score(all_labels, predicted)
        # Use zero_division=0 to handle potential errors when no positive predictions are made
        precision = precision_score(all_labels, predicted, zero_division=0)
        recall = recall_score(all_labels, predicted, zero_division=0)
        f1 = f1_score(all_labels, predicted, zero_division=0)

        # Store results
        results.append({
            'threshold': threshold,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        })

    # Print threshold results (optional, test_model prints main metrics)
    print("Metrics for different thresholds:")
    for r in results:
         print(f"  Threshold: {r['threshold']:.1f}, Acc: {r['accuracy']:.4f}, Prec: {r['precision']:.4f}, Rec: {r['recall']:.4f}, F1: {r['f1']:.4f}")


    # Plot results (similar to training plots but showing metrics vs threshold)
    thresholds = [r['threshold'] for r in results]
    accuracies = [r['accuracy'] for r in results]
    precisions = [r['precision'] for r in results]
    recalls = [r['recall'] for r in results]
    f1_scores = [r['f1'] for r in results]

    plt.figure(figsize=(12, 8))
    plt.plot(thresholds, accuracies, 'bo-', label='Accuracy')
    plt.plot(thresholds, precisions, 'go-', label='Precision')
    plt.plot(thresholds, recalls, 'ro-', label='Recall')
    plt.plot(thresholds, f1_scores, 'mo-', label='F1 Score')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.title('Metrics vs Threshold (RoBERTa)')
    plt.legend()
    plt.grid(True)
    # Save the plot with a different name
    plt.savefig('threshold_metrics_roberta.png')
    plt.close()

    return results


def predict_similarity(model, tokenizer, code_block1, code_block2, device, max_length=512):
    """
    Predict the similarity score between two raw code strings using the trained model.

    Args:
        model: The trained RobertaForSequenceClassification model.
        tokenizer: The tokenizer for the model.
        code_block1: The first code string.
        code_block2: The second code string.
        device: The device to run inference on (e.g., 'cuda', 'cpu').
        max_length: Maximum token length for tokenization.

    Returns:
        A float similarity score between 0 and 1.
    """
    print("\n--- SIMILARITY PREDICTION (RoBERTa) ---")
    # Print a snippet of the code for context
    print(f"Code 1: {code_block1[:100]}..." if len(code_block1) > 100 else code_block1)
    print(f"Code 2: {code_block2[:100]}..." if len(code_block2) > 100 else code_block2)

    # Tokenize the pair of code strings
    print("Tokenizing code pair...")
    tokens = tokenizer(
        code_block1,
        code_block2,
        return_tensors="pt", # Return PyTorch tensors
        padding="max_length", # Pad to max_length
        truncation=True,     # Truncate if longer than max_length
        max_length=max_length
    )

    # Move input tensors to the specified device
    inputs = {key: value.to(device) for key, value in tokens.items()}
    print(f"Tokenized inputs shape: {inputs['input_ids'].shape}")


    # Make prediction
    model.eval() # Set model to evaluation mode
    with torch.no_grad(): # Disable gradient calculation
        # Forward pass
        outputs = model(**inputs)
        # Get raw logits
        logits = outputs.logits # Assuming outputs has a 'logits' attribute

        # Apply sigmoid to get the probability for the positive class (similarity)
        similarity_score = torch.sigmoid(logits).item() # Get the scalar value

    print(f"Predicted similarity score: {similarity_score:.4f}")
    return similarity_score


# --- Main Execution Block ---
if __name__ == "__main__":
    # Print PyTorch and CUDA information
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")

    # Run the full pipeline to train the model
    # Adjust max_samples and num_epochs based on your resources and desired training time
    trained_model, tokenizer = full_pipeline(max_samples=1000, batch_size=32, num_epochs=10) # Reduced epochs for quicker run

    # Test the model on a separate test set
    test_metrics = test_model(trained_model, tokenizer, test_samples=200, batch_size=32)

    # Load raw test data to create a test loader for threshold and custom testing
    raw_test_dataset_for_eval = CodeSimilarityDataset('test', max_samples=200)
    tokenized_test_dataset_for_eval = TokenizedCodeSimilarityDataset(
        raw_test_dataset_for_eval.samples,
        tokenizer,
        tokenizer.model_max_length
    )
    test_loader_for_eval = DataLoader(
        tokenized_test_dataset_for_eval,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )

    # Test with different thresholds using the dedicated test loader
    threshold_results = test_with_different_thresholds(trained_model, test_loader_for_eval, threshold_range=np.arange(0.1, 1.0, 0.05)) # More granular thresholds

    # Test on some custom examples
    # You can add your own custom code pairs here to test the model interactively
    custom_examples = []

    # Add a few examples from the test set to custom examples for a quick check
    # Ensure you have enough samples loaded in raw_test_dataset_for_eval
    num_custom_examples_from_test = min(5, len(raw_test_dataset_for_eval))
    print(f"\n--- Preparing {num_custom_examples_from_test} custom examples from test set ---")
    for i in range(num_custom_examples_from_test):
         example = raw_test_dataset_for_eval[i] # Get raw sample from the initial load
         custom_examples.append((
             example['func1'],
             example['func2'],
             example['label'] # Only label is needed, id1/id2 are not used in this model
         ))

    # Add some truly custom, hand-written examples if you have them
    # Example of highly similar code (maybe just variable name change)
    code_a = """
    int add(int a, int b) {
        return a + b;
    }
    """
    code_b = """
    int sum(int x, int y) {
        return x + y;
    }
    """
    custom_examples.append((code_a, code_b, 1)) # Expect similar (label 1)

    # Example of non-similar code
    code_c = """
    int multiply(int a, int b) {
        return a * b;
    }
    """
    code_d = """
    double divide(double x, double y) {
        if (y == 0) throw new IllegalArgumentException("Division by zero");
        return x / y;
    }
    """
    custom_examples.append((code_c, code_d, 0)) # Expect non-similar (label 0)


    # Run custom example tests
    if custom_examples:
        print("\n--- Running tests on custom examples ---")
        custom_results = []
        # For custom examples, we don't need PIDs with the current model
        for i, (code1, code2, expected_label) in enumerate(custom_examples):
             similarity = predict_similarity(
                 trained_model,
                 tokenizer,
                 code1,
                 code2,
                 trained_model.device # Use the device the model is on
             )

             predicted_label = 1 if similarity > 0.5 else 0
             match = predicted_label == expected_label

             result_item = {
                 'example': i + 1,
                 'similarity': similarity,
                 'predicted_label': predicted_label,
                 'expected_label': expected_label,
                 'match': match
             }
             custom_results.append(result_item)

             print(
                 f"Example {i + 1}: Similarity = {similarity:.4f}, Predicted = {predicted_label}, Expected = {expected_label}, Match = {match}"
             )

        # Calculate overall accuracy on custom examples
        overall_custom_accuracy = sum(r['match'] for r in custom_results) / len(custom_results)
        print(f"\nOverall accuracy on custom examples: {overall_custom_accuracy:.4f}")


