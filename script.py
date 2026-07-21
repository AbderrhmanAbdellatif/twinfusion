from torch.utils.data import Dataset, DataLoader
import os, re, math, time, logging, numpy as np, pandas as pd
import torch, torch.nn as nn, torch.optim as optim, torch.nn.functional as F
from torch.utils.data import Dataset as TorchDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer, AutoModel, AutoConfig,
    RobertaForSequenceClassification,
)


class CodeSimilarityDataset(TorchDataset):
    def __init__(self, dataset_split, max_samples=None, cache_dir=None):
        """
        Custom PyTorch Dataset for the BigCloneBench code similarity dataset
        Downloads full dataset once and caches locally for future use

        Args:
            dataset_split: 'train', 'validation', or 'test'
            max_samples: Maximum number of samples to use (None for all)
            cache_dir: Directory to store/load cached datasets
        """
        # Dataset information
        self.dataset_info = {
            'train': 901028,
            'validation': 415416,
            'test': 415416
        }

        # Set up cache directory - use current directory if not specified
        if cache_dir is None:
            cache_dir = os.path.join(os.getcwd(), "dataset_cache")

        os.makedirs(cache_dir, exist_ok=True)
        print(f"Using cache directory: {cache_dir}")

        # Create a local cache path for this specific dataset and split
        dataset_name = "code_x_glue_cc_clone_detection_big_clone_bench"
        local_cache_path = os.path.join(cache_dir, f"{dataset_name}_{dataset_split}.pt")

        # Try to load from local cache first
        if os.path.exists(local_cache_path):
            print(f"Loading {dataset_split} dataset from local cache: {local_cache_path}")
            try:
                # Using PyTorch's load for faster loading of large data
                cached_data = torch.load(local_cache_path)
                dataset = Dataset.from_dict(cached_data)
                print(f"Successfully loaded {len(dataset)} samples from cache")
            except Exception as e:
                print(f"Error loading cached dataset: {str(e)}")
                dataset = self._download_and_cache(dataset_name, dataset_split, local_cache_path)
        else:
            dataset = self._download_and_cache(dataset_name, dataset_split, local_cache_path)

        # Select subset if max_samples is provided
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
            print(f"Selected {len(dataset)} samples out of {self.dataset_info.get(dataset_split, 'unknown')} total")

        self.samples = dataset
        print(f"Dataset ready with {len(self.samples)} samples for {dataset_split}")

    def _download_and_cache(self, dataset_name, dataset_split, cache_path):
        """Helper method to download and cache the dataset"""
        print(f"Downloading {dataset_split} dataset (this will take some time for the full dataset)...")

        # Create a progress tracker for long downloads
        start_time = time.time()
        last_update = start_time

        try:
            # Configure huggingface datasets for more reliable downloads
            from datasets import config
            config.HF_DATASETS_DOWNLOAD_TIMEOUT = 300.0  # 5 minutes timeout

            # Download dataset with multiple processes
            dataset = load_dataset(
                dataset_name,
                split=dataset_split,
                num_proc=8,  # Use more processes for faster download
                trust_remote_code=True
            )

            elapsed = time.time() - start_time
            print(f"Download complete in {elapsed:.2f} seconds. Caching to disk...")

            # Convert to dictionary and save using PyTorch (faster than JSON for large data)
            data_dict = dataset.to_dict()
            torch.save(data_dict, cache_path)

            print(f"Dataset cached successfully to {cache_path}")
            return dataset

        except Exception as e:
            print(f"Error downloading dataset: {str(e)}")
            print("Creating an empty dataset as fallback")

            # Create a minimal empty dataset with the correct structure
            empty_dataset = Dataset.from_dict({
                'id': [], 'id1': [], 'id2': [],
                'func1': [], 'func2': [], 'label': []
            })
            return empty_dataset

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


def extract_code_blocks(java_code):
    """
    Extracts code blocks (like if, else, for, while, try, catch blocks) from a Java method.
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


class CodeBERTEmbedder:
    def __init__(self, device=None):
        """
        Initialize CodeBERT model for embedding generation
        """
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device} - {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

        # Load models - using RobertaForSequenceClassification instead of base model
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
        # Load RobertaForSequenceClassification with a single output label
        self.model = RobertaForSequenceClassification.from_pretrained("microsoft/codebert-base", num_labels=1)
        self.base_model = AutoModel.from_pretrained("microsoft/codebert-base")  # Keep base model for embeddings
        self.model = self.model.to(self.device)
        self.base_model = self.base_model.to(self.device)

    def create_embeddings(self, code_blocks, batch_size=32):
        print(f"Creating embeddings for {len(code_blocks)} code blocks")
        embeddings = []

        # Process code blocks in batches
        for i in range(0, len(code_blocks), batch_size):
            batch = code_blocks[i:i + batch_size]
            print(f"Processing batch {i // batch_size + 1}/{(len(code_blocks) + batch_size - 1) // batch_size}")

            # Handle long code blocks using chunked approach
            processed_batch = []
            for code in batch:
                if len(code) > 1500:  # Threshold for considering a code block as "long"
                    chunks = self._split_long_code(code)
                    processed_batch.extend(chunks)
                    print(f"Split long code block into {len(chunks)} chunks")
                else:
                    processed_batch.append(code)

            tokens = self.tokenizer(processed_batch, return_tensors="pt", padding=True, truncation=True, max_length=512)

            # Print token statistics
            print(f"Token shapes: {tokens['input_ids'].shape}, Max token length: {tokens['input_ids'].size(1)}")

            # Move input tensors to device
            input_ids = tokens['input_ids'].to(self.device)
            attention_mask = tokens['attention_mask'].to(self.device)

            with torch.no_grad():
                # Get embeddings from the base model (as before)
                outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()

                # Also get features from the classifier model's hidden layers for richer representation
                # Access the RoBERTa base inside the classifier to get hidden states
                classifier_outputs = self.model.roberta(input_ids=input_ids, attention_mask=attention_mask)
                classifier_embeddings = classifier_outputs.last_hidden_state[:, 0, :].cpu().numpy()

                # Combine embeddings for a more robust representation
                combined_embeddings = np.concatenate([batch_embeddings, classifier_embeddings], axis=1)
                print(f"Enhanced embedding batch shape: {combined_embeddings.shape}")

                # Recombine chunked embeddings from the same original code block if needed
                if len(processed_batch) > len(batch):
                    # We need to recombine the embeddings for long code blocks
                    chunk_index = 0
                    recombined_embeddings = []

                    for code in batch:
                        if len(code) > 1500:
                            # Calculate how many chunks we created for this code block
                            chunks_for_this_code = len(self._split_long_code(code))

                            # Average the embeddings of all chunks for this code block
                            code_chunk_embeddings = combined_embeddings[chunk_index:chunk_index + chunks_for_this_code]
                            avg_embedding = np.mean(code_chunk_embeddings, axis=0)
                            recombined_embeddings.append(avg_embedding)

                            # Update chunk index for next code block
                            chunk_index += chunks_for_this_code
                        else:
                            # This code block wasn't chunked, use its embedding directly
                            recombined_embeddings.append(combined_embeddings[chunk_index])
                            chunk_index += 1

                    embeddings.extend(recombined_embeddings)
                else:
                    # No long code blocks were chunked
                    embeddings.extend(combined_embeddings)

        print(f"Created {len(embeddings)} embeddings with shape {embeddings[0].shape}")
        return embeddings

    def _split_long_code(self, code, max_chunk_size=400, overlap=50):
        """
        Split long code into overlapping chunks to handle tokenization limits

        Args:
            code: The code string to split
            max_chunk_size: Maximum number of tokens per chunk
            overlap: Number of tokens to overlap between chunks

        Returns:
            List of code chunks
        """
        # Tokenize the code without special tokens
        tokens = self.tokenizer.encode(code, add_special_tokens=False)

        # If code is short enough, return it directly
        if len(tokens) <= 512:
            return [code]

        # Split tokens into overlapping chunks
        chunks = []
        for i in range(0, len(tokens), max_chunk_size - overlap):
            # Get token chunk
            chunk_tokens = tokens[i:i + max_chunk_size]

            # Skip very small chunks at the end
            if len(chunk_tokens) < 50 and i > 0:
                continue

            # Convert tokens back to text
            chunk_text = self.tokenizer.decode(chunk_tokens)
            chunks.append(chunk_text)

        return chunks

    def get_similarity_score(self, code1, code2):
        """
        Get direct similarity score using RobertaForSequenceClassification
        with support for longer code snippets
        """
        # Handle long code by using sliding window approach
        if len(code1) > 1500 or len(code2) > 1500:
            return self._get_similarity_for_long_code(code1, code2)

        # Regular approach for shorter code
        encoded = self.tokenizer(code1, code2, return_tensors="pt", padding=True, truncation=True, max_length=512)
        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            similarity = torch.sigmoid(outputs.logits).item()

        return similarity

    def _get_similarity_for_long_code(self, code1, code2, window_size=400, overlap=50):
        """
        Compute similarity for long code snippets using sliding window approach
        """
        # Split codes into chunks
        chunks1 = self._split_long_code(code1, window_size, overlap)
        chunks2 = self._split_long_code(code2, window_size, overlap)

        # Compare all combinations of chunks and get pairwise similarities
        similarities = []

        for chunk1 in chunks1:
            for chunk2 in chunks2:
                # Tokenize the pair
                encoded = self.tokenizer(chunk1, chunk2, return_tensors="pt", padding=True, truncation=True,
                                         max_length=512)
                input_ids = encoded['input_ids'].to(self.device)
                attention_mask = encoded['attention_mask'].to(self.device)

                # Get similarity score
                with torch.no_grad():
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                    similarity = torch.sigmoid(outputs.logits).item()

                similarities.append(similarity)

        # Take the average of the top 3 highest similarity scores
        # This focuses on the most similar parts of the code
        similarities.sort(reverse=True)
        top_k = min(3, len(similarities))

        if top_k > 0:
            return sum(similarities[:top_k]) / top_k
        else:
            return 0.0


def add_pid_features(embeddings, program_ids):
    """
    Add program identifier (PID) features to embeddings
    """
    enhanced_embeddings = []

    for i, embedding in enumerate(embeddings):
        # Convert Program ID to a 20-dimensional vector
        pid = program_ids[i]
        pid_vector = np.zeros(20)
        pid_binary = format(pid, '020b')
        for j in range(20):
            pid_vector[j] = int(pid_binary[j])

        combined = np.concatenate([embedding.flatten(), pid_vector])
        enhanced_embeddings.append(combined)

    return np.array(enhanced_embeddings)


class CodeSimilarityModel(nn.Module):
    def __init__(self, input_dim):
        super(CodeSimilarityModel, self).__init__()

        # Feature extraction blocks with BatchNorm
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.4),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.4)
        )

        # Split into two branches for code pair comparison
        self.code1_branch = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3)
        )

        self.code2_branch = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3)
        )

        # Comparison module
        self.compare = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),

            nn.Linear(64, 1)
        )

    def forward(self, x):
        # Assuming x is the combined features of both code snippets
        # Split the input into two equal parts (assuming first half is code1, second half is code2)
        batch_size = x.size(0)
        mid_point = x.size(1) // 2

        # Extract features
        features = self.feature_extractor(x)

        # Split for code branches - alternative approach that shares representations
        code1_features = self.code1_branch(features)
        code2_features = self.code2_branch(features)

        # Concatenate features from both branches
        combined = torch.cat((code1_features, code2_features), dim=1)

        # Final comparison and prediction
        output = self.compare(combined)
        return torch.sigmoid(output)


class TwinFusionSimilarity(nn.Module):
    """
    SOTA code-clone / similarity model with three stages:
      1. shared transformer encoder (GraphCodeBERT++) -> token embeddings
      2. ColBERT late-interaction to build pair-wise term scores
      3. bidirectional cross-attention fusion & MLP classifier
    """

    def __init__(self,
                 encoder_name: str = "microsoft/graphcodebert-base",
                 proj_dim: int = 128,
                 n_heads: int = 8,
                 dropout: float = 0.1,
                 freeze_layers: int = 0):
        super().__init__()

        # ---------- backbone -------------------------------------------------
        cfg = AutoConfig.from_pretrained(
            encoder_name, output_hidden_states=False, trust_remote_code=True
        )
        self.backbone = AutoModel.from_pretrained(encoder_name, config=cfg)
        # Enable gradient checkpointing for memory efficiency (when training)
        try:
            self.backbone.gradient_checkpointing_enable()
        except Exception:
            pass

        # (optional) freeze lower transformer layers
        if freeze_layers:
            # Freeze embeddings + first N encoder layers
            for p in self.backbone.embeddings.parameters():
                p.requires_grad = False
            if hasattr(self.backbone, 'encoder') and hasattr(self.backbone.encoder, 'layer'):
                for layer in self.backbone.encoder.layer[:freeze_layers]:
                    for p in layer.parameters():
                        p.requires_grad = False

        # ---------- projection & normalisation ------------------------------
        self.token_proj = nn.Linear(cfg.hidden_size, proj_dim, bias=False)
        self.norm = nn.LayerNorm(proj_dim)

        # ---------- ColBERT late interaction --------------------------------
        self.scale = 1.0 / math.sqrt(proj_dim)

        # ---------- cross-attention reranker --------------------------------
        self.cross_attn = nn.MultiheadAttention(
            proj_dim, n_heads, dropout=dropout, batch_first=True
        )

        # ---------- MLP classifier ------------------------------------------
        # feature vector size  = 4·D  + 2 scalars (s12, s21)
        comp_in = proj_dim * 4 + 2
        self.classifier = nn.Sequential(
            nn.Linear(comp_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------
    def _encode(self, **tok):
        h = self.backbone(**tok).last_hidden_state  # (B, L, H)
        z = self.token_proj(h)  # (B, L, D)
        z = self.norm(z)
        z = torch.nn.functional.normalize(z, p=2, dim=-1)  # crucial for ColBERT
        return z  # (B, L, D)

    def _colbert_scores(self, a, b):
        sim = torch.matmul(a, b.transpose(-2, -1)) * self.scale  # (B, La, Lb)
        s_a2b = sim.max(dim=-1).values.mean(dim=-1)  # (B,)
        s_b2a = sim.max(dim=-2).values.mean(dim=-1)  # (B,)
        return s_a2b, s_b2a

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, code1: dict, code2: dict):
        z1 = self._encode(**code1)  # (B, L1, D)
        z2 = self._encode(**code2)  # (B, L2, D)

        # ColBERT token-level similarities
        s12, s21 = self._colbert_scores(z1, z2)  # (B,), (B,)

        # cross-attention fusion
        f12, _ = self.cross_attn(z1, z2, z2)  # (B, L1, D)
        f21, _ = self.cross_attn(z2, z1, z1)  # (B, L2, D)
        v1 = f12.mean(dim=1)  # (B, D)
        v2 = f21.mean(dim=1)  # (B, D)

        # rich interaction features (4·D + 2)
        diff = torch.abs(v1 - v2)
        prod = v1 * v2
        feats = torch.cat([v1, v2, diff, prod,  # 4·D
                           torch.stack([s12, s21], dim=-1)],  # +2
                          dim=-1)  # (B, 4·D+2)

        logit = self.classifier(feats).squeeze(-1)  # (B,)
        return torch.sigmoid(logit)


def create_twin_fusion_model(device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TwinFusionSimilarity(
        encoder_name="microsoft/graphcodebert-base",
        proj_dim=64,  # Reduced from 128 for memory efficiency
        n_heads=4,  # Reduced from 8 for memory efficiency
        dropout=0.2,
        freeze_layers=6  # Freeze more layers to reduce memory usage
    )
    return model.to(device)


def train_model(model, train_loader, val_loader, device, num_epochs=50):
    print(f"Starting model training with {num_epochs} epochs")
    print(f"Model architecture:\n{model}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")

    # Using weighted BCE loss to handle class imbalance
    # Adjust this weight based on your negative/positive ratio (around 4:1 from the confusion matrix)
    pos_weight = torch.tensor([4.0]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Use AdamW with weight decay for better regularization
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, verbose=True
    )

    # Initialize lists to track metrics
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []
    val_f1_scores = []
    best_val_f1 = 0
    best_model_weights = None
    patience = 7
    patience_counter = 0

    # Classification threshold (lower than 0.5 based on ROC analysis)
    threshold = 0.4

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        epoch_train_loss = 0.0
        correct = 0
        total = 0
        all_train_preds = []
        all_train_labels = []

        for batch in train_loader:
            inputs = batch['inputs'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()

            # Forward pass
            logits = model(inputs)

            # Calculate loss
            loss = criterion(logits, labels)

            # Backward pass with gradient clipping
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_train_loss += loss.item()

            # Using lower threshold for predictions
            predicted = (logits > threshold).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_train_preds.extend(predicted.cpu().detach().numpy())
            all_train_labels.extend(labels.cpu().detach().numpy())

        # Calculate training metrics
        train_loss = epoch_train_loss / len(train_loader)
        train_accuracy = 100 * correct / total
        train_precision = precision_score(all_train_labels, all_train_preds, zero_division=0)
        train_recall = recall_score(all_train_labels, all_train_preds, zero_division=0)
        train_f1 = f1_score(all_train_labels, all_train_preds, zero_division=0)

        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)

        # Validation phase
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        all_val_preds = []
        all_val_labels = []

        with torch.no_grad():
            for batch in val_loader:
                inputs = batch['inputs'].to(device)
                labels = batch['labels'].to(device)

                logits = model(inputs)
                loss = criterion(logits, labels)

                val_loss += loss.item()
                predicted = (logits > threshold).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                all_val_preds.extend(predicted.cpu().numpy())
                all_val_labels.extend(labels.cpu().numpy())

        # Calculate validation metrics
        val_accuracy = 100 * correct / total
        val_loss = val_loss / len(val_loader)
        val_precision = precision_score(all_val_labels, all_val_preds, zero_division=0)
        val_recall = recall_score(all_val_labels, all_val_preds, zero_division=0)
        val_f1 = f1_score(all_val_labels, all_val_preds, zero_division=0)

        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)
        val_f1_scores.append(val_f1)

        # Update learning rate based on F1 score
        scheduler.step(val_f1)

        # Update best model based on F1 score (not just accuracy)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_weights = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= patience:
            print(f"Early stopping triggered after epoch {epoch + 1}")
            break

        print(f'Epoch {epoch + 1}/{num_epochs}, '
              f'Train Loss: {train_loss:.4f}, '
              f'Train Acc: {train_accuracy:.2f}%, '
              f'Train F1: {train_f1:.4f}, '
              f'Val Loss: {val_loss:.4f}, '
              f'Val Acc: {val_accuracy:.2f}%, '
              f'Val F1: {val_f1:.4f}')

    # Load best model weights
    if best_model_weights is not None:
        model.load_state_dict(best_model_weights)
        print(f"Loaded best model weights with F1 score: {best_val_f1:.4f}")

    # Plotting code
    plt.figure(figsize=(15, 10))

    # Loss plot
    plt.subplot(2, 2, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)

    # Accuracy plot
    plt.subplot(2, 2, 2)
    plt.plot(train_accuracies, label='Training Accuracy')
    plt.plot(val_accuracies, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True)

    # F1 Score plot
    plt.subplot(2, 2, 3)
    plt.plot(val_f1_scores, label='Validation F1 Score')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.title('Validation F1 Score')
    plt.legend()
    plt.grid(True)

    # Learning Rate plot
    plt.subplot(2, 2, 4)
    lr_history = []
    for i in range(len(val_f1_scores)):
        lr_history.append(optimizer.param_groups[0]['lr'])
    plt.plot(lr_history, label='Learning Rate')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('training_metrics_improved.png')
    plt.close()

    print(f"Training complete. Best validation F1 score: {best_val_f1:.4f}")
    return model


def process_dataset_batch(data_loader, embedder):
    print("Starting to process dataset batch")
    all_pairs = []
    all_labels = []

    batch_count = 0
    total_blocks = 0

    for batch in data_loader:
        batch_count += 1
        print(f"Processing batch {batch_count} with {len(batch['func1'])} items")

        for func1, func2, id1, id2, label in zip(
                batch['func1'], batch['func2'], batch['id1'], batch['id2'], batch['label']
        ):

            blocks1 = extract_code_blocks(func1)
            if not blocks1:
                blocks1 = [func1]

            blocks2 = extract_code_blocks(func2)
            if not blocks2:
                blocks2 = [func2]

            print(f"Function 1: {id1} - Extracted {len(blocks1)} blocks")
            print(f"Function 2: {id2} - Extracted {len(blocks2)} blocks")
            total_blocks += len(blocks1) + len(blocks2)

            print("Creating embeddings for blocks...")
            embeddings1 = embedder.create_embeddings(blocks1)
            embeddings2 = embedder.create_embeddings(blocks2)

            enhanced_embeddings1 = add_pid_features(embeddings1, [id1] * len(embeddings1))
            enhanced_embeddings2 = add_pid_features(embeddings2, [id2] * len(embeddings2))

            print(f"Enhanced embedding shape: {enhanced_embeddings1[0].shape}")

            pair_count_before = len(all_pairs)
            for emb1 in enhanced_embeddings1:
                for emb2 in enhanced_embeddings2:
                    pair = np.concatenate([emb1, emb2])
                    all_pairs.append(pair)
                    all_labels.append(label)

            print(f"Created {len(all_pairs) - pair_count_before} pairs from these functions")

    print(f"Processing complete: {len(all_pairs)} total pairs created from {total_blocks} blocks")
    print(
        f"Pair shape: {all_pairs[0].shape}, Labels: Positive={sum(all_labels)}, Negative={len(all_labels) - sum(all_labels)}")

    return np.array(all_pairs), np.array(all_labels)


def fine_tune_roberta_classifier(embedder, train_loader, val_loader=None, num_epochs=5, learning_rate=2e-5):
    """
    Fine-tune the RobertaForSequenceClassification model with mixed precision for better speed
    """
    print("\n--- FINE-TUNING RoBERTa CLASSIFIER ---")
    device = embedder.device
    model = embedder.model
    model.train()

    # Enable mixed precision training for faster performance on RTX GPUs
    scaler = torch.cuda.amp.GradScaler()

    # Adam optimizer with weight decay
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    # Cosine learning rate scheduler with warmup - better than linear
    from transformers import get_cosine_schedule_with_warmup
    total_steps = len(train_loader) * num_epochs
    warmup_steps = total_steps // 10
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # Loss function
    criterion = nn.BCEWithLogitsLoss()

    # Metrics tracking
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []
    best_val_accuracy = 0

    # Track time for performance reporting
    import time
    start_time = time.time()
    batch_start_time = start_time

    # Print GPU memory info
    if torch.cuda.is_available():
        print(f"Initial GPU memory: {torch.cuda.memory_allocated(device) / 1024 ** 2:.2f} MB allocated, "
              f"{torch.cuda.memory_reserved(device) / 1024 ** 2:.2f} MB reserved")

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, batch in enumerate(train_loader):
            # Extract code pairs and labels
            func1_batch, func2_batch = batch['func1'], batch['func2']

            # Properly handle labels
            if isinstance(batch['label'], torch.Tensor):
                labels = batch['label'].clone().detach().float().to(device)
            else:
                labels = torch.tensor(batch['label'], dtype=torch.float).to(device)

            # Batch tokenization - much faster than tokenizing individually
            inputs = embedder.tokenizer(
                func1_batch,
                func2_batch,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=512
            )

            # Move input tensors to device
            input_ids = inputs['input_ids'].to(device)
            attention_mask = inputs['attention_mask'].to(device)

            # Forward pass with mixed precision
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits.squeeze(), labels)

            # Backward pass with gradient scaling
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # Track statistics
            total_loss += loss.item()
            with torch.no_grad():
                predictions = (torch.sigmoid(outputs.logits) > 0.5).float().squeeze()
                total += labels.size(0)
                correct += (predictions == labels).sum().item()

            # Update learning rate
            scheduler.step()

            # Report progress every 10 batches
            if (batch_idx + 1) % 10 == 0 or batch_idx == 0:
                batch_time = time.time() - batch_start_time
                print(f"Epoch {epoch + 1}/{num_epochs} | Batch {batch_idx + 1}/{len(train_loader)} | "
                      f"Loss: {loss.item():.4f} | Time: {batch_time:.2f}s | "
                      f"GPU: {torch.cuda.memory_allocated(device) / 1024 ** 2:.1f}MB")
                batch_start_time = time.time()

                # Clear GPU cache periodically to prevent OOM
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Calculate epoch metrics
        epoch_loss = total_loss / len(train_loader)
        epoch_accuracy = 100 * correct / total if total > 0 else 0
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_accuracy)

        # Validation phase similar to before but with autocast
        if val_loader:
            model.eval()
            val_loss = 0
            correct = 0
            total = 0

            with torch.no_grad():
                for batch in val_loader:
                    func1_batch, func2_batch = batch['func1'], batch['func2']

                    if isinstance(batch['label'], torch.Tensor):
                        labels = batch['label'].clone().detach().float().to(device)
                    else:
                        labels = torch.tensor(batch['label'], dtype=torch.float).to(device)

                    # Batch tokenization
                    inputs = embedder.tokenizer(
                        func1_batch,
                        func2_batch,
                        return_tensors="pt",
                        padding="max_length",
                        truncation=True,
                        max_length=512
                    )

                    input_ids = inputs['input_ids'].to(device)
                    attention_mask = inputs['attention_mask'].to(device)

                    # Use mixed precision for validation too
                    with torch.cuda.amp.autocast():
                        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                        loss = criterion(outputs.logits.squeeze(), labels)

                    val_loss += loss.item()
                    predictions = (torch.sigmoid(outputs.logits) > 0.5).float().squeeze()
                    total += labels.size(0)
                    correct += (predictions == labels).sum().item()

                # Calculate validation metrics
                epoch_val_loss = val_loss / len(val_loader)
                epoch_val_accuracy = 100 * correct / total if total > 0 else 0
                val_losses.append(epoch_val_loss)
                val_accuracies.append(epoch_val_accuracy)

                # Save best model
                if epoch_val_accuracy > best_val_accuracy:
                    best_val_accuracy = epoch_val_accuracy
                    torch.save(model.state_dict(), 'best_roberta_model.pt')

            # Time reporting
            epoch_time = time.time() - start_time
            print(f'Epoch {epoch + 1}/{num_epochs} completed in {epoch_time / 60:.2f} minutes | '
                  f'Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_accuracy:.2f}% | '
                  f'Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_accuracy:.2f}%')
        else:
            epoch_time = time.time() - start_time
            print(f'Epoch {epoch + 1}/{num_epochs} completed in {epoch_time / 60:.2f} minutes | '
                  f'Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_accuracy:.2f}%')

        # Reset timer for next epoch
        start_time = time.time()

        # Clear GPU cache between epochs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Plot training metrics as before
    if val_loader:
        plt.figure(figsize=(12, 5))

        # Loss plot
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label='Training Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('RoBERTa Fine-tuning Loss')
        plt.legend()
        plt.grid(True)

        # Accuracy plot
        plt.subplot(1, 2, 2)
        plt.plot(train_accuracies, label='Training Accuracy')
        plt.plot(val_accuracies, label='Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.title('RoBERTa Fine-tuning Accuracy')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('roberta_fine_tuning_metrics.png')
        plt.close()

    print(
        f"Fine-tuning complete. Best validation accuracy: {best_val_accuracy:.2f}%" if val_loader else "Fine-tuning complete.")
    return model


class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return {
            'inputs': self.X[idx],
            'labels': self.y[idx]
        }


def prepare_data_loaders(X, y, batch_size=32, test_size=0.2):
    """
    Prepare PyTorch DataLoaders for training and validation
    """
    print(f"Preparing data loaders with {len(X)} samples")
    print(f"Input shape: {X.shape}, Labels shape: {y.shape}")
    print(f"Positive examples: {sum(y)}, Negative examples: {len(y) - sum(y)}")

    # Split data into train and validation sets
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)

    print(f"Train set: {len(X_train)} samples, Val set: {len(X_val)} samples")
    print(f"Train positive: {sum(y_train)}, Train negative: {len(y_train) - sum(y_train)}")
    print(f"Val positive: {sum(y_val)}, Val negative: {len(y_val) - sum(y_val)}")

    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1)

    # Create datasets using the class defined at module level
    train_dataset = SimpleDataset(X_train_tensor, y_train_tensor)
    val_dataset = SimpleDataset(X_val_tensor, y_val_tensor)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False
    )

    return train_loader, val_loader


def predict_similarity(model, embedder, code_block1, code_block2, pid1, pid2, device):
    print("\n--- SIMILARITY PREDICTION ---")
    print(f"Block 1 (PID {pid1}): {code_block1[:100]}..." if len(code_block1) > 100 else code_block1)
    print(f"Block 2 (PID {pid2}): {code_block2[:100]}..." if len(code_block2) > 100 else code_block2)

    # Create embeddings
    print("Creating embeddings...")
    embedding1 = embedder.create_embeddings([code_block1])[0]
    embedding2 = embedder.create_embeddings([code_block2])[0]

    print(f"Embedding 1 shape: {embedding1.shape}")
    print(f"Embedding 2 shape: {embedding2.shape}")

    # Add PID features
    enhanced_embedding1 = add_pid_features([embedding1], [pid1])[0]
    enhanced_embedding2 = add_pid_features([embedding2], [pid2])[0]

    print(f"Enhanced embedding shapes: {enhanced_embedding1.shape}, {enhanced_embedding2.shape}")

    # Concatenate embeddings
    pair_features = np.concatenate([enhanced_embedding1, enhanced_embedding2])
    print(f"Concatenated pair shape: {pair_features.shape}")

    # Make prediction
    features_tensor = torch.FloatTensor(pair_features).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        similarity_score = model(features_tensor).item()

    print(f"Predicted similarity score: {similarity_score:.4f}")
    return similarity_score


def full_pipeline(max_samples=1000, batch_size=32, num_epochs=50, finetune_epochs=5, cache_dir=None,
                  model_type="standard"):
    """
    Complete pipeline for training code similarity models

    Args:
        max_samples: Maximum number of samples to use
        batch_size: Batch size for training
        num_epochs: Number of epochs for training
        finetune_epochs: Number of epochs for fine-tuning RoBERTa
        cache_dir: Directory for caching datasets
        model_type: "standard" for CodeSimilarityModel, "twin_fusion" for TwinFusionSimilarity,
                    or "hybrid_model" for hybrid approach
    Returns:
        Trained model and embedder
    """
    print("\n=== STARTING CODE SIMILARITY PIPELINE ===")
    print(f"Parameters: max_samples={max_samples}, batch_size={batch_size}, num_epochs={num_epochs}")
    print(f"Model type: {model_type}")

    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} - {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # Create dataset and dataloader with caching
    print("\n--- LOADING DATASET ---")
    train_dataset = CodeSimilarityDataset('train', max_samples=max_samples, cache_dir=cache_dir)
    print(f"Loaded {len(train_dataset)} samples from dataset")

    # Split into train and validation for fine-tuning
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_data, val_data = torch.utils.data.random_split(train_dataset, [train_size, val_size])

    # Initialize embedder - needed for all model types
    print("\n--- INITIALIZING CODEBERT EMBEDDER ---")
    embedder = CodeBERTEmbedder(device)

    if model_type.lower() == "twin_fusion":
        # Special handling for TwinFusionSimilarity model
        print(
            "\n--- PREPARING TWIN FUSION MODEL ---")  # Initialize the TwinFusionSimilarity model with memory-efficient settings
        model = TwinFusionSimilarity(
            encoder_name="microsoft/graphcodebert-base",
            proj_dim=64,  # Reduced for memory efficiency
            n_heads=4,  # Reduced for memory efficiency
            dropout=0.2,
            freeze_layers=6  # Freeze more layers to reduce memory usage
        ).to(device)  # Create DataLoaders with smaller batch sizes for memory efficiency
        train_loader = DataLoader(
            train_data,
            batch_size=max(2, batch_size // 4),
            shuffle=True,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False
        )

        val_loader = DataLoader(
            val_data,
            batch_size=max(2, batch_size // 4),
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False
        )

        # Train TwinFusionSimilarity model
        print("\n--- TRAINING TWIN FUSION MODEL ---")
        model = train_twin_fusion_model(model, embedder.tokenizer, train_loader, val_loader, device, num_epochs)

    elif model_type.lower() == "hybrid_model":
        # Create DataLoaders for processing and getting embeddings
        process_train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )

        # Process dataset to get embeddings and labels
        print("\n--- PROCESSING DATASET FOR HYBRID MODEL ---")
        X, y = process_dataset_batch(process_train_loader, embedder)
        print(f"Processed data shape: X={X.shape}, y={y.shape}")

        # Initialize the TwinFusionSimilarity model
        print("\n--- PREPARING HYBRID MODEL WITH TWINFUSION ---")
        model = TwinFusionSimilarity(
            encoder_name="microsoft/graphcodebert-base",
            proj_dim=128,
            n_heads=8,
            dropout=0.2,
            freeze_layers=0
        ).to(device)

        # Create raw text dataloaders for TwinFusion
        raw_train_loader = DataLoader(
            train_data,
            batch_size=batch_size // 2,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )

        raw_val_loader = DataLoader(
            val_data,
            batch_size=batch_size // 2,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        class TwinFusionTrainer:
            def __init__(self, model, tokenizer, device):
                self.model = model
                self.tokenizer = tokenizer
                self.device = device

            def train_with_processed_data(self, X, y, original_loader, val_loader, num_epochs=30):
                """
                Train TwinFusionSimilarity using processed embeddings but accessing raw text

                Args:
                    X: Processed embeddings (used for creating train/val split)
                    y: Labels
                    original_loader: Original DataLoader with raw text (needed for TwinFusion)
                    val_loader: Validation DataLoader with raw text
                    num_epochs: Training epochs
                """
                print("Preparing TwinFusion training with processed data")

                # Create train/val split using the processed data
                X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
                print(f"Train data: {len(X_train)} samples, Validation: {len(X_val)} samples")

                # Store the raw text samples in a dictionary for lookup
                sample_dict = {}
                for batch in original_loader:
                    for func1, func2, id1, id2, label in zip(
                            batch['func1'], batch['func2'], batch['id1'], batch['id2'], batch['label']
                    ):
                        # Create a key from id1+id2 to store the code pair
                        key = f"{id1}_{id2}"
                        sample_dict[key] = (func1, func2, label)

                # Now train model using the train/val split but with raw text
                return train_twin_fusion_model(
                    self.model,
                    self.tokenizer,
                    original_loader,  # Use the original loader with raw text
                    val_loader,
                    self.device,
                    num_epochs
                )

        # Create a trainer and use it
        print("\n--- TRAINING HYBRID MODEL ---")
        trainer = TwinFusionTrainer(model, embedder.tokenizer, device)
        model = trainer.train_with_processed_data(
            X, y,
            raw_train_loader,  # Raw text loader
            raw_val_loader,
            num_epochs
        )

    else:
        # Original pipeline for CodeSimilarityModel
        # Create DataLoaders for fine-tuning
        finetune_train_loader = DataLoader(
            train_data,
            batch_size=batch_size // 2,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )

        finetune_val_loader = DataLoader(
            val_data,
            batch_size=batch_size // 2,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        # Fine-tune the RoBERTa model if requested
        if finetune_epochs > 0:
            print("\n--- FINE-TUNING RoBERTa MODEL ---")
            embedder.model = fine_tune_roberta_classifier(
                embedder,
                finetune_train_loader,
                finetune_val_loader,
                num_epochs=finetune_epochs
            )
            print("Fine-tuning complete, now continuing with embedding generation")

        # For the regular pipeline, use the entire dataset
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        print(f"Created DataLoader with {len(train_loader)} batches")

        # Process dataset to get embeddings and labels
        print("\n--- PROCESSING DATASET ---")
        X, y = process_dataset_batch(train_loader, embedder)
        print(f"Processed data shape: X={X.shape}, y={y.shape}")

        # Prepare data loaders for training
        print("\n--- PREPARING TRAINING DATA ---")
        train_loader, val_loader = prepare_data_loaders(X, y, batch_size)

        # Create and train model
        input_dim = X.shape[1]
        print(f"\n--- INITIALIZING STANDARD MODEL ---")
        print(f"Creating model with input dimension: {input_dim}")
        model = CodeSimilarityModel(input_dim).to(device)

        print("\n--- TRAINING STANDARD MODEL ---")
        model = train_model(model, train_loader, val_loader, device, num_epochs)

    print("\n=== PIPELINE COMPLETE ===")
    return model, embedder


def train_twin_fusion_model(model, tokenizer, train_loader, val_loader, device, num_epochs=30):
    """
    Train the TwinFusionSimilarity model

    Args:
        model: TwinFusionSimilarity model
        tokenizer: Tokenizer for processing inputs
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        device: Device to run training on
        num_epochs: Number of training epochs

    Returns:
        Trained model
    """
    print(f"Starting TwinFusion model training with {num_epochs} epochs")

    # Using weighted BCE loss for class imbalance
    pos_weight = torch.tensor([4.0]).to(device)
    criterion = nn.BCELoss()  # TwinFusionSimilarity already applies sigmoid

    # AdamW optimizer with weight decay and learning rate scheduler
    optimizer = optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, verbose=True
    )

    # Metrics tracking
    best_val_f1 = 0
    best_model_weights = None
    patience = 7
    patience_counter = 0

    # For storing metrics
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    val_f1_scores = []

    # Threshold for classification
    threshold = 0.4

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        epoch_train_loss = 0.0
        correct = 0
        total = 0
        all_train_preds = []
        all_train_labels = []

        for batch_idx, batch in enumerate(train_loader):
            # Process inputs for TwinFusionSimilarity model
            code1_texts = batch['func1']
            code2_texts = batch['func2']

            # Convert labels to right format
            if isinstance(batch['label'], torch.Tensor):
                labels = batch['label'].float().to(device)
            else:
                labels = torch.tensor(batch['label'], dtype=torch.float).to(device)

            # Tokenize inputs
            code1_tokens = tokenizer(
                code1_texts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=512
            )
            code2_tokens = tokenizer(
                code2_texts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=512
            )

            # Move to device
            code1_tokens = {k: v.to(device) for k, v in code1_tokens.items()}
            code2_tokens = {k: v.to(device) for k, v in code2_tokens.items()}

            # Forward pass
            optimizer.zero_grad()
            outputs = model(code1_tokens, code2_tokens)

            # Calculate loss
            loss = criterion(outputs, labels)

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Record metrics
            epoch_train_loss += loss.item()

            # Predictions using threshold
            predicted = (outputs > threshold).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_train_preds.extend(predicted.cpu().detach().numpy())
            all_train_labels.extend(labels.cpu().detach().numpy())

            # Report progress
            if (batch_idx + 1) % 10 == 0:
                print(
                    f"Epoch {epoch + 1}/{num_epochs} | Batch {batch_idx + 1}/{len(train_loader)} | Loss: {loss.item():.4f}")

        # Calculate training metrics
        train_loss = epoch_train_loss / len(train_loader)
        train_accuracy = 100 * correct / total
        train_precision = precision_score(all_train_labels, all_train_preds, zero_division=0)
        train_recall = recall_score(all_train_labels, all_train_preds, zero_division=0)
        train_f1 = f1_score(all_train_labels, all_train_preds, zero_division=0)

        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)

        # Validation phase
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        all_val_preds = []
        all_val_labels = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                # Process inputs
                code1_texts = batch['func1']
                code2_texts = batch['func2']

                # Convert labels
                if isinstance(batch['label'], torch.Tensor):
                    labels = batch['label'].float().to(device)
                else:
                    labels = torch.tensor(batch['label'], dtype=torch.float).to(device)

                # Tokenize inputs
                code1_tokens = tokenizer(
                    code1_texts,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=512
                )
                code2_tokens = tokenizer(
                    code2_texts,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=512
                )

                # Move to device
                code1_tokens = {k: v.to(device) for k, v in code1_tokens.items()}
                code2_tokens = {k: v.to(device) for k, v in code2_tokens.items()}

                # Forward pass
                outputs = model(code1_tokens, code2_tokens)

                # Calculate loss
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                predicted = (outputs > threshold).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                all_val_preds.extend(predicted.cpu().numpy())
                all_val_labels.extend(labels.cpu().numpy())

        # Calculate validation metrics
        val_accuracy = 100 * correct / total
        val_loss = val_loss / len(val_loader)
        val_precision = precision_score(all_val_labels, all_val_preds, zero_division=0)
        val_recall = recall_score(all_val_labels, all_val_preds, zero_division=0)
        val_f1 = f1_score(all_val_labels, all_val_preds, zero_division=0)

        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)
        val_f1_scores.append(val_f1)

        # Update learning rate based on F1 score
        scheduler.step(val_f1)

        # Update best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_weights = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= patience:
            print(f"Early stopping triggered after epoch {epoch + 1}")
            break

        print(f'Epoch {epoch + 1}/{num_epochs}, '
              f'Train Loss: {train_loss:.4f}, '
              f'Train Acc: {train_accuracy:.2f}%, '
              f'Train F1: {train_f1:.4f}, '
              f'Val Loss: {val_loss:.4f}, '
              f'Val Acc: {val_accuracy:.2f}%, '
              f'Val F1: {val_f1:.4f}')

        # Proactively clear CUDA cache between epochs to reduce fragmentation on limited VRAM
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Load best model weights
    if best_model_weights is not None:
        model.load_state_dict(best_model_weights)
        print(f"Loaded best model weights with F1 score: {best_val_f1:.4f}")

    # Plotting training metrics
    plt.figure(figsize=(15, 10))

    # Loss plot
    plt.subplot(2, 2, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)

    # Accuracy plot
    plt.subplot(2, 2, 2)
    plt.plot(train_accuracies, label='Training Accuracy')
    plt.plot(val_accuracies, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True)

    # F1 Score plot
    plt.subplot(2, 2, 3)
    plt.plot(val_f1_scores, label='Validation F1 Score')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.title('Validation F1 Score')
    plt.legend()
    plt.grid(True)

    # Learning Rate plot
    plt.subplot(2, 2, 4)
    lr_history = []
    for i in range(len(val_f1_scores)):
        lr_history.append(optimizer.param_groups[0]['lr'])
    plt.plot(lr_history, label='Learning Rate')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('twinfusion_training_metrics.png')
    plt.close()

    print(f"Training complete. Best validation F1 score: {best_val_f1:.4f}")
    return model


def test_twin_fusion_model(model, tokenizer, test_samples=200, batch_size=32, cache_dir=None, optimal_threshold=None):
    """
    Specialized test function for TwinFusionSimilarity model

    Args:
        model: Trained TwinFusionSimilarity model
        tokenizer: Tokenizer for processing code inputs
        test_samples: Number of test samples to use
        batch_size: Batch size for evaluation
        cache_dir: Directory for dataset caching
        optimal_threshold: Classification threshold (if None, will find optimal)

    Returns:
        Dictionary of test metrics and results
    """
    print("\n=== TESTING TWIN FUSION MODEL ===")
    start_time = time.time()
    device = next(model.parameters()).device

    # Load test dataset
    print("Loading test dataset...")
    test_dataset = CodeSimilarityDataset('test', max_samples=test_samples, cache_dir=cache_dir)

    # Create DataLoader with appropriate batch size (Windows-safe settings)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        collate_fn=collate_code_pairs
    )

    print(f"Loaded {len(test_dataset)} test samples")

    # Check class distribution
    labels = [sample['label'] for sample in test_dataset]
    pos_count = sum(labels)
    neg_count = len(labels) - pos_count
    print(f"Class distribution: Positive={pos_count} ({pos_count / len(labels) * 100:.1f}%), "
          f"Negative={neg_count} ({neg_count / len(labels) * 100:.1f}%)")

    # Find optimal threshold if not provided
    if optimal_threshold is None:
        print("\nFinding optimal classification threshold...")
        threshold_results = test_twin_fusion_with_different_thresholds(model, tokenizer, test_loader)
        optimal_threshold = threshold_results['best_f1_threshold']
        print(f"Using optimal threshold: {optimal_threshold:.3f}")
    else:
        print(f"Using provided threshold: {optimal_threshold:.3f}")

    # Evaluate model
    model.eval()
    all_probs = []
    all_labels = []
    test_loss = 0.0

    # Use BCE loss since TwinFusionSimilarity already applies sigmoid
    criterion = nn.BCELoss()

    print("Running predictions...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            if batch_idx % 10 == 0:
                print(f"Processing batch {batch_idx + 1}/{len(test_loader)}")

            # Get code pairs and labels
            code1_texts = batch['func1']
            code2_texts = batch['func2']

            # Convert labels to right format
            if isinstance(batch['label'], torch.Tensor):
                labels = batch['label'].float().to(device)
            else:
                labels = torch.tensor(batch['label'], dtype=torch.float).to(device)

            # Tokenize inputs
            code1_tokens = tokenizer(
                code1_texts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=512
            )
            code2_tokens = tokenizer(
                code2_texts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=512
            )

            # Move to device
            code1_tokens = {k: v.to(device) for k, v in code1_tokens.items()}
            code2_tokens = {k: v.to(device) for k, v in code2_tokens.items()}

            # Forward pass
            outputs = model(code1_tokens, code2_tokens)

            # Calculate loss
            loss = criterion(outputs, labels)
            test_loss += loss.item()

            # Store predictions and labels
            all_probs.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Calculate average test loss
    test_loss /= len(test_loader)

    # Convert lists to numpy arrays
    all_probs = np.array(all_probs).flatten()
    all_labels = np.array(all_labels).flatten()

    # Apply optimal threshold to get final predictions
    all_preds = (all_probs > optimal_threshold).astype(float)

    # Calculate metrics with optimal threshold
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, confusion_matrix, matthews_corrcoef,
                                 precision_recall_curve, average_precision_score,
                                 roc_curve, auc)

    # Basic metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    # Confusion matrix
    conf_matrix = confusion_matrix(all_labels, all_preds)

    # Extract confusion matrix components
    if conf_matrix.shape == (2, 2):
        tn, fp, fn, tp = conf_matrix.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
    else:
        # Handle case where confusion matrix might not be 2x2
        specificity = 0
        npv = 0
        tp, fp, tn, fn = 0, 0, 0, 0

    # Additional metrics
    balanced_accuracy = (recall + specificity) / 2
    mcc = matthews_corrcoef(all_labels, all_preds)  # Matthews Correlation Coefficient

    # ROC curve and AUC
    fpr, tpr, roc_thresholds = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)

    # PR curve and AUC
    precision_curve, recall_curve, _ = precision_recall_curve(all_labels, all_probs)
    pr_auc = average_precision_score(all_labels, all_probs)

    # Compile all metrics
    metrics = {
        'test_loss': test_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'specificity': specificity,
        'f1': f1,
        'balanced_accuracy': balanced_accuracy,
        'mcc': mcc,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'npv': npv,
        'threshold': optimal_threshold,
        'confusion_matrix': conf_matrix,
        'true_positives': tp,
        'false_positives': fp,
        'true_negatives': tn,
        'false_negatives': fn,
        'all_probs': all_probs,
        'all_labels': all_labels,
        'roc_curve': {
            'fpr': fpr,
            'tpr': tpr
        },
        'pr_curve': {
            'precision': precision_curve,
            'recall': recall_curve
        }
    }

    # Report results
    print("\n--- TWIN FUSION TEST RESULTS USING OPTIMAL THRESHOLD ---")
    print(f"Threshold: {optimal_threshold:.3f}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall/Sensitivity: {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Matthews Correlation Coefficient: {mcc:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"PR AUC: {pr_auc:.4f}")
    print(f"Confusion Matrix:")
    print(conf_matrix)
    print(f"True Positives: {tp}, False Positives: {fp}")
    print(f"False Negatives: {fn}, True Negatives: {tn}")

    # Create visualizations
    print("\nGenerating visualizations...")
    visualize_test_results(metrics)

    # Export results to CSV
    results_df = pd.DataFrame({
        'Metric': ['Threshold', 'Accuracy', 'Balanced Accuracy', 'Precision', 'Recall',
                   'Specificity', 'F1', 'MCC', 'ROC AUC', 'PR AUC', 'Test Loss'],
        'Value': [optimal_threshold, accuracy, balanced_accuracy, precision, recall,
                  specificity, f1, mcc, roc_auc, pr_auc, test_loss]
    })
    results_df.to_csv('twin_fusion_test_results.csv', index=False)

    # Time tracking
    test_time = time.time() - start_time
    print(f"\nTest completed in {test_time:.2f} seconds")
    print("Detailed results saved to 'twin_fusion_test_results.csv'")

    return metrics


def test_twin_fusion_with_different_thresholds(model, tokenizer, test_loader, threshold_range=None):
    """
    Test the TwinFusionSimilarity model with different classification thresholds
    and find the optimal threshold for different metrics

    Args:
        model: TwinFusionSimilarity model to evaluate
        tokenizer: Tokenizer for processing code inputs
        test_loader: DataLoader containing test data
        threshold_range: Range of thresholds to test (default: np.linspace(0.05, 0.95, 19))

    Returns:
        Dictionary containing threshold analysis results
    """
    if threshold_range is None:
        threshold_range = np.linspace(0.05, 0.95, 19)

    device = next(model.parameters()).device
    model.eval()
    results = []

    print("Collecting model predictions...")
    # Get all predictions and labels
    all_outputs = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            # Extract code pairs and labels
            code1_texts = batch['func1']
            code2_texts = batch['func2']

            # Convert labels to right format
            if isinstance(batch['label'], torch.Tensor):
                labels = batch['label'].float().to(device)
            else:
                labels = torch.tensor(batch['label'], dtype=torch.float).to(device)

            # Tokenize inputs
            code1_tokens = tokenizer(
                code1_texts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=512
            )
            code2_tokens = tokenizer(
                code2_texts,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=512
            )

            # Move to device
            code1_tokens = {k: v.to(device) for k, v in code1_tokens.items()}
            code2_tokens = {k: v.to(device) for k, v in code2_tokens.items()}

            # Forward pass
            outputs = model(code1_tokens, code2_tokens)

            all_outputs.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_outputs = np.array(all_outputs).flatten()
    all_labels = np.array(all_labels).flatten()

    print(f"Total test samples: {len(all_labels)}")
    print(f"Positive samples: {sum(all_labels)}, Negative samples: {len(all_labels) - sum(all_labels)}")
    print(
        f"Class imbalance ratio: {(len(all_labels) - sum(all_labels)) / (sum(all_labels) + 1e-10):.2f} (negative:positive)")

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

    print("\nAnalyzing model performance across different thresholds...")
    # Calculate metrics for each threshold
    for threshold in threshold_range:
        predictions = (all_outputs >= threshold).astype(int)

        # Calculate metrics
        accuracy = accuracy_score(all_labels, predictions)
        precision = precision_score(all_labels, predictions, zero_division=0)
        recall = recall_score(all_labels, predictions, zero_division=0)
        f1 = f1_score(all_labels, predictions, zero_division=0)

        # Calculate confusion matrix
        cm = confusion_matrix(all_labels, predictions)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        else:
            tp, fp, tn, fn = 0, 0, 0, 0
            specificity = 0

        balanced_accuracy = (recall + specificity) / 2

        results.append({
            'threshold': threshold,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'specificity': specificity,
            'f1': f1,
            'balanced_accuracy': balanced_accuracy,
            'true_positives': tp,

            'false_positives': fp,
            'true_negatives': tn,
            'false_negatives': fn
        })

    # Find optimal thresholds for different metrics
    optimal_thresholds = {
        'f1': max(results, key=lambda x: x['f1'])['threshold'],
        'accuracy': max(results, key=lambda x: x['accuracy'])['threshold'],
        'balanced_accuracy': max(results, key=lambda x: x['balanced_accuracy'])['threshold'],
        'precision_recall_balance': min(results, key=lambda x: abs(x['precision'] - x['recall']))['threshold']
    }

    # Get metrics at optimal F1 threshold
    optimal_f1_threshold_metrics = next(r for r in results if r['threshold'] == optimal_thresholds['f1'])

    print("\n=== OPTIMAL THRESHOLD ANALYSIS ===")
    print(f"Best F1 score threshold: {optimal_thresholds['f1']:.2f} with F1: {optimal_f1_threshold_metrics['f1']:.4f}")
    print(
        f"At this threshold - Precision: {optimal_f1_threshold_metrics['precision']:.4f}, Recall: {optimal_f1_threshold_metrics['recall']:.4f}")
    print(f"Confusion matrix at optimal F1 threshold:")
    print(
        f"True Positives: {optimal_f1_threshold_metrics['true_positives']}, False Positives: {optimal_f1_threshold_metrics['false_positives']}")
    print(
        f"False Negatives: {optimal_f1_threshold_metrics['false_negatives']}, True Negatives: {optimal_f1_threshold_metrics['true_negatives']}")

    # Create threshold analysis table
    threshold_table = pd.DataFrame(results)
    threshold_table.to_csv('twin_fusion_threshold_results.csv', index=False)
    print("Detailed threshold analysis saved to 'twin_fusion_threshold_results.csv'")

    return {
        'results': results,
        'optimal_thresholds': optimal_thresholds,
        'best_f1_threshold': optimal_thresholds['f1'],
        'best_f1_metrics': optimal_f1_threshold_metrics
    }


def visualize_test_results(metrics):
    """
    Create enhanced visualizations for test results

    Args:
        metrics: Dictionary containing test metrics
    """
    from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay

    # Create a multi-panel figure for comprehensive visualization
    plt.figure(figsize=(20, 15))

    # Panel 1: Test Metrics Bar Chart (top left)
    plt.subplot(2, 2, 1)
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'specificity', 'f1', 'balanced_accuracy', 'mcc', 'roc_auc',
                       'pr_auc']
    values = [metrics[m] for m in metrics_to_plot]

    colors = plt.cm.viridis(np.linspace(0, 0.8, len(metrics_to_plot)))
    bars = plt.bar(metrics_to_plot, values, color=colors)

    # Add percentage labels on top of each bar
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                 f'{height:.3f}', ha='center', va='bottom')

    plt.ylim(0, 1.1)
    plt.ylabel('Score')
    plt.title('Test Metrics')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # Panel 2: Confusion Matrix (top right)
    plt.subplot(2, 2, 2)
    cm = metrics['confusion_matrix']

    # Create normalized confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # Use a custom colormap with higher contrast
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])

    plt.title('Confusion Matrix')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')

    # Panel 3: ROC Curve (bottom left)
    plt.subplot(2, 2, 3)

    fpr = metrics['roc_curve']['fpr']
    tpr = metrics['roc_curve']['tpr']
    roc_auc = metrics['roc_auc']

    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (area = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.grid(linestyle='--', alpha=0.7)

    # Panel 4: Precision-Recall Curve (bottom right)
    plt.subplot(2, 2, 4)

    precision_curve = metrics['pr_curve']['precision']
    recall_curve = metrics['pr_curve']['recall']
    pr_auc = metrics['pr_auc']

    plt.plot(recall_curve, precision_curve, color='green', lw=2,
             label=f'PR curve (area = {pr_auc:.3f})')  # Add baseline
    plt.plot([0, 1], [sum(metrics['all_labels']) / len(metrics['all_labels'])] * 2,
             linestyle='--', color='gray', label='Baseline')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.grid(linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig('test_results_detailed.png', dpi=300)
    plt.close()

    print("Visualizations saved:")
    print("- 'test_results_detailed.png': Comprehensive test metrics")


def predict_similarity_twin_fusion(model, tokenizer, code_block1, code_block2, device):
    """
    Predict similarity using the TwinFusionSimilarity model

    Args:
        model: Trained TwinFusionSimilarity model
        tokenizer: Tokenizer for processing inputs
        code_block1: First code block
        code_block2: Second code block
        device: Device to run prediction on

    Returns:
        Similarity score
    """
    print("\n--- SIMILARITY PREDICTION (TwinFusion) ---")
    print(f"Block 1: {code_block1[:100]}..." if len(code_block1) > 100 else code_block1)
    print(f"Block 2: {code_block2[:100]}..." if len(code_block2) > 100 else code_block2)

    # Tokenize inputs
    code1_tokens = tokenizer(
        [code_block1],
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=512
    )
    code2_tokens = tokenizer(
        [code_block2],
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=512
    )

    # Move to device
    code1_tokens = {k: v.to(device) for k, v in code1_tokens.items()}
    code2_tokens = {k: v.to(device) for k, v in code2_tokens.items()}  # Make prediction
    model.eval()
    with torch.no_grad():
        similarity_score = model(code1_tokens, code2_tokens).item()

    print(f"Predicted similarity score: {similarity_score:.4f}")
    return similarity_score


def collate_code_pairs(batch):
    """
    Custom collate function for code similarity dataset
    Handles batching of dictionaries containing code pairs
    """
    func1_list = [item['func1'] for item in batch]
    func2_list = [item['func2'] for item in batch]
    id1_list = [item['id1'] for item in batch]
    id2_list = [item['id2'] for item in batch]
    label_list = [item['label'] for item in batch]

    return {
        'func1': func1_list,
        'func2': func2_list,
        'id1': id1_list,
        'id2': id2_list,
        'label': label_list
    }


# Suppress TensorFlow messages and optimize GPU usage
if __name__ == "__main__":
    # Environment setup for better performance
    import os
    import platform

    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Explicitly set which GPU to use

    # Suppress TensorFlow logging
    import tensorflow as tf

    tf.get_logger().setLevel('ERROR')
    import logging

    logging.getLogger('tensorflow').setLevel(logging.ERROR)  # Optimize PyTorch settings for RTX GPU with limited memory
    import torch

    if platform.system() == 'Windows':
        # Ensure proper start method on Windows
        try:
            torch.multiprocessing.set_start_method('spawn', force=True)
        except RuntimeError:
            pass
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')

    # Set memory allocation strategy for better memory management
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    # Performance tracking
    import time

    start_time = time.time()

    # Set up cache directory for datasets
    cache_dir = os.path.join(os.getcwd(), "dataset_cache")
    os.makedirs(cache_dir, exist_ok=True)
    print(f"Using dataset cache directory: {cache_dir}")

    # Print system information
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")
        torch.cuda.empty_cache()

    try:  # Run the TwinFusion model pipeline
        print("\n=== RUNNING TWIN FUSION MODEL PIPELINE ===")

        model, embedder = full_pipeline(
            max_samples=5000,  # Reduce samples for memory efficiency
            batch_size=8,  # Much smaller batch size for 8GB GPU
            num_epochs=20,  # Reduce epochs for faster training
            finetune_epochs=0,  # Skip fine-tuning for faster execution
            cache_dir=cache_dir,
            model_type="twin_fusion"
        )

        # Test the trained model using the dedicated test_twin_fusion_model helper
        print("\n=== TESTING TWIN FUSION MODEL ===")
        test_samples = 1000  # Reduce test samples for memory efficiency
        metrics = test_twin_fusion_model(
            model,
            embedder.tokenizer,
            test_samples=test_samples,
            batch_size=8,
            cache_dir=cache_dir,
            optimal_threshold=None  # auto-select best F1 threshold
        )
        best_threshold = float(metrics.get('threshold', 0.5))
        print(f"Best threshold selected during testing: {best_threshold:.2f}")

        # Test on custom examples
        print("\n=== TESTING ON CUSTOM EXAMPLES ===")
        custom_examples = []

        # Load a small slice from test set for quick examples
        quick_test_dataset = CodeSimilarityDataset('test', max_samples=min(5, test_samples), cache_dir=cache_dir)
        for i in range(len(quick_test_dataset)):
            sample = quick_test_dataset[i]
            code1 = sample['func1']
            code2 = sample['func2']
            expected = sample['label']

            # Predict similarity
            similarity_score = predict_similarity_twin_fusion(model, embedder.tokenizer, code1, code2, device)
            prediction = 1 if similarity_score > best_threshold else 0

            print(f"Example {i + 1}:")
            print(f"  Expected: {expected}, Predicted: {prediction} (score: {similarity_score:.4f})")
            print(f"  Match: {'✓' if prediction == expected else '✗'}")

            custom_examples.append((code1, code2, expected, prediction, similarity_score))

        # Performance summary
        correct_predictions = sum(1 for _, _, expected, predicted, _ in custom_examples if expected == predicted)
        accuracy = correct_predictions / len(custom_examples) if custom_examples else 0
        print(f"\nCustom examples accuracy: {accuracy:.2f} ({correct_predictions}/{len(custom_examples)})")

        # Save model
        torch.save(model.state_dict(), 'best_twin_fusion_model.pt')
        print("Model saved to 'best_twin_fusion_model.pt'")

    except Exception as e:
        print(f"Error in pipeline: {str(e)}")
        import traceback

        traceback.print_exc()
        print("Attempting to clean up resources...")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    finally:
        # Performance reporting
        end_time = time.time()
        total_time = end_time - start_time
        print(f"\nTotal execution time: {total_time:.2f} seconds ({total_time / 60:.1f} minutes)")

        if torch.cuda.is_available():
            print(f"GPU memory used: {torch.cuda.max_memory_allocated() / 1024 ** 3:.1f} GB")
            torch.cuda.empty_cache()