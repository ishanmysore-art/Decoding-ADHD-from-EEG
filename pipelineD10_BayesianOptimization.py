# Importing libraries
import torch.nn as nn
import torch.nn.functional as F
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
import numpy as np
import scipy.io as sio
import networkx as nx
from scipy.signal import periodogram
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
import torch
import os
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
import optuna
warnings.filterwarnings('ignore')

device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')

# Improved EEGNet with 5 eigenmodes and better architecture
class ImprovedEEGNet(nn.Module):
    def __init__(self, cnn_channels=64, kernel_size=5, gru_hidden=128, mlp_hidden=64, modes=5, timesteps=256):
        super(ImprovedEEGNet, self).__init__()
        
        # Multi-scale CNN feature extraction
        self.conv1 = nn.Conv1d(modes, cnn_channels//2, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(modes, cnn_channels//2, kernel_size=7, padding=3)
        self.conv3 = nn.Conv1d(cnn_channels, cnn_channels, kernel_size=kernel_size, padding=kernel_size//2)
        
        self.bn1 = nn.BatchNorm1d(cnn_channels)
        self.bn2 = nn.BatchNorm1d(cnn_channels)
        self.dropout1 = nn.Dropout(0.2)
        self.dropout2 = nn.Dropout(0.3)
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(embed_dim=cnn_channels, num_heads=8, batch_first=True)
        
        # Bidirectional GRU
        self.gru = nn.GRU(
            input_size=cnn_channels,
            hidden_size=gru_hidden,
            num_layers=2,
            dropout=0.2,
            batch_first=True,
            bidirectional=True
        )
        
        # Koopman operator with residual connection
        self.koopman = nn.Linear(gru_hidden * 2, gru_hidden * 2, bias=False)
        self.koopman_norm = nn.LayerNorm(gru_hidden * 2)
        
        # Decoder
        self.decoder = nn.Linear(gru_hidden * 2, cnn_channels)
        
        # Improved classifier with skip connections
        self.classifier = nn.Sequential(
            nn.Linear(gru_hidden * 2, mlp_hidden * 2),
            nn.LayerNorm(mlp_hidden * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(mlp_hidden * 2, mlp_hidden),
            nn.LayerNorm(mlp_hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(mlp_hidden, 2)
        )
        
        # Feature fusion layer - updated for 5 modes
        self.feature_fusion = nn.Linear(gru_hidden * 2 + modes * 3, gru_hidden * 2)

    def forward(self, x, clock_features=None):
        # Multi-scale CNN
        conv1_out = F.relu(self.conv1(x))
        conv2_out = F.relu(self.conv2(x))
        cnn_out = torch.cat([conv1_out, conv2_out], dim=1)
        cnn_out = F.relu(self.bn1(self.conv3(cnn_out)))
        cnn_out = self.dropout1(cnn_out)
        
        # Reshape for attention and GRU
        cnn_target = cnn_out.permute(0, 2, 1)  # (batch, timesteps, channels)
        
        # Self-attention
        attn_out, _ = self.attention(cnn_target, cnn_target, cnn_target)
        attn_out = attn_out + cnn_target  # Residual connection
        
        # Bidirectional GRU
        rnn_out, _ = self.gru(attn_out)
        rnn_out = self.dropout2(rnn_out)
        
        # Koopman operator with residual connection
        koopman_out = self.koopman(rnn_out)
        koopman_out = self.koopman_norm(koopman_out + rnn_out)
        
        # Reconstruction
        reconstructed = self.decoder(koopman_out)
        
        # Use both final state and global average pooling
        final_state = koopman_out[:, -1, :]
        avg_state = torch.mean(koopman_out, dim=1)
        combined_state = final_state + avg_state
        
        # Feature fusion with clock features if provided
        if clock_features is not None:
            combined_state = self.feature_fusion(torch.cat([combined_state, clock_features], dim=1))
        
        # Classification
        logits = self.classifier(combined_state)
        
        return logits, reconstructed, cnn_target

# Enhanced data augmentation functions
def augment_signal(signal, augment_type='noise', noise_level=0.05):
    """Apply various augmentation techniques to EEG signals"""
    augmented = signal.copy()
    
    if augment_type == 'noise':
        # Add gaussian noise
        noise = np.random.normal(0, noise_level, signal.shape)
        augmented = signal + noise
        
    elif augment_type == 'scale':
        # Scale amplitude
        scale_factor = np.random.uniform(0.8, 1.2)
        augmented = signal * scale_factor
        
    elif augment_type == 'shift':
        # Time shift (circular)
        shift_amount = np.random.randint(-20, 21)
        augmented = np.roll(signal, shift_amount, axis=0)
        
    elif augment_type == 'smooth':
        # Smooth with gaussian filter
        sigma = np.random.uniform(0.5, 2.0)
        for ch in range(signal.shape[1]):
            augmented[:, ch] = gaussian_filter1d(signal[:, ch], sigma=sigma)
            
    elif augment_type == 'channel_dropout':
        # Randomly set some channels to zero
        n_dropout = np.random.randint(1, 4)  # Drop 1-3 channels
        dropout_channels = np.random.choice(signal.shape[1], n_dropout, replace=False)
        augmented[:, dropout_channels] = 0
        
    return augmented

def extract_overlapping_windows(signal, window_size=256, overlap=0.5, min_windows=3):
    """Extract overlapping windows from a signal to create multiple samples"""
    if signal.shape[0] < window_size:
        # If signal is too short, pad it
        pad_size = window_size - signal.shape[0]
        signal = np.pad(signal, ((0, pad_size), (0, 0)), mode='reflect')
    
    step_size = int(window_size * (1 - overlap))
    windows = []
    
    for start in range(0, signal.shape[0] - window_size + 1, step_size):
        end = start + window_size
        windows.append(signal[start:end])
    
    # Ensure we have at least min_windows
    while len(windows) < min_windows:
        # Add augmented versions if we need more windows
        base_window = windows[0] if windows else signal[:window_size]
        aug_types = ['noise', 'scale', 'shift', 'smooth']
        aug_type = np.random.choice(aug_types)
        augmented = augment_signal(base_window, aug_type)
        windows.append(augmented)
    
    return windows

def create_augmented_samples(signal, n_augmentations=5):
    """Create multiple augmented versions of a signal"""
    augmented_samples = [signal]  # Include original
    
    aug_types = ['noise', 'scale', 'shift', 'smooth', 'channel_dropout']
    
    for i in range(n_augmentations):
        aug_type = aug_types[i % len(aug_types)]
        augmented = augment_signal(signal, aug_type)
        augmented_samples.append(augmented)
    
    return augmented_samples

# Function to ensure exactly 19 channels
def ensure_19_channels(signal):
    """
    Ensure the signal has exactly 19 channels.
    If it has fewer, interpolate to 19.
    If it has more, select the first 19.
    """
    current_channels = signal.shape[1]
    
    if current_channels == 19:
        return signal
    elif current_channels < 19:
        # Interpolate to 19 channels
        print(f"    Interpolating from {current_channels} to 19 channels")
        
        # Create interpolation function for each time point
        old_indices = np.linspace(0, 18, current_channels)
        new_indices = np.arange(19)
        
        new_signal = np.zeros((signal.shape[0], 19))
        
        for t in range(signal.shape[0]):
            f = interp1d(old_indices, signal[t, :], kind='linear', 
                        bounds_error=False, fill_value='extrapolate')
            new_signal[t, :] = f(new_indices)
        
        return new_signal
    else:
        # Select first 19 channels
        print(f"    Selecting first 19 channels from {current_channels}")
        return signal[:, :19]

# Improved Laplacian basis computation with 5 eigenmodes
def improved_compute_laplacian_basis(eeg_data, target_timesteps=256):
    print(f"\n🔍 Computing improved Laplacian eigenmode features (5 modes) for {len(eeg_data)} samples...")
    
    if not eeg_data:
        print("❌ No EEG data provided")
        return np.array([])
    
    # All signals should have 19 channels at this point
    n_channels = 19
    
    features = []
    
    # Compute global statistics for normalization
    all_signals = np.concatenate([sig for sig in eeg_data], axis=0)
    global_mean = np.mean(all_signals, axis=0)
    global_std = np.std(all_signals, axis=0) + 1e-8
    
    # Pre-compute a stable Laplacian basis using all data
    print("🔧 Computing stable Laplacian basis...")
    sample_signals = eeg_data[::max(1, len(eeg_data)//50)]  # Sample every 50th signal
    correlations = []
    
    for sig in sample_signals:
        sig_norm = (sig - global_mean) / global_std
        corr = np.corrcoef(sig_norm.T)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        correlations.append(corr)
    
    # Average correlation matrix
    avg_corr = np.mean(correlations, axis=0)
    avg_corr += 1e-6 * np.eye(n_channels)
    
    # Build stable graph
    G = nx.Graph()
    threshold = np.percentile(np.abs(avg_corr), 70)  # Use top 30% correlations
    
    for i in range(n_channels):
        for j in range(i+1, n_channels):
            if np.abs(avg_corr[i, j]) > threshold:
                G.add_edge(i, j, weight=np.abs(avg_corr[i, j]))
    
    # Compute stable Laplacian
    try:
        L = nx.normalized_laplacian_matrix(G, weight='weight').todense()
        L = np.nan_to_num(L, nan=0.0, posinf=0.0, neginf=0.0)
        eigenvals, stable_eigvecs = np.linalg.eigh(L)
        
        # Select eigenvectors corresponding to smallest non-zero eigenvalues (top 5)
        valid_idx = eigenvals > 1e-10
        if np.sum(valid_idx) >= 5:
            stable_eigvecs = stable_eigvecs[:, valid_idx][:, :5]
        else:
            stable_eigvecs = stable_eigvecs[:, :5]
            
    except Exception as e:
        print(f"⚠️ Stable Laplacian computation failed: {e}")
        stable_eigvecs = np.eye(n_channels)[:, :5]
    
    print(f"✅ Stable eigenvectors shape: {stable_eigvecs.shape}")
    
    # Process each signal with the stable basis
    for idx, signal in enumerate(eeg_data):
        try:
            # Normalize signal
            signal = (signal - global_mean) / global_std
            
            # Handle length - ensure exactly target_timesteps
            if signal.shape[0] != target_timesteps:
                if signal.shape[0] > target_timesteps:
                    # Take middle portion
                    start = (signal.shape[0] - target_timesteps) // 2
                    signal = signal[start:start + target_timesteps]
                else:
                    # Pad with reflection
                    pad_size = target_timesteps - signal.shape[0]
                    signal = np.pad(signal, ((0, pad_size), (0, 0)), mode='reflect')
            
            # Ensure we have exactly 19 channels
            assert signal.shape[1] == 19, f"Expected 19 channels, got {signal.shape[1]}"
            assert signal.shape[0] == target_timesteps, f"Expected {target_timesteps} timesteps, got {signal.shape[0]}"
            
            # Project signal using stable eigenvectors
            try:
                projected = signal @ stable_eigvecs
                features.append(projected)
            except Exception as e:
                print(f"⚠️ Projection failed for sample {idx}: {e}")
                continue
                
        except Exception as e:
            print(f"❌ Error processing sample {idx}: {e}")
            continue
        
        if (idx + 1) % 200 == 0:
            print(f"    Processed {idx + 1}/{len(eeg_data)} samples")
    
    if not features:
        print("❌ No valid features computed")
        return np.array([])
    
    print(f"✅ Successfully computed {len(features)} feature samples with 5 eigenmodes")
    return np.stack(features)

# Enhanced preprocessing with multiple samples per file
def enhanced_preprocess_group(folder_path, label, samples_per_file=8, window_size=256, overlap=0.5):
    """
    Enhanced preprocessing that extracts multiple samples per file
    """
    samples, labels = [], []
    print(f"\n📂 Loading group from folder: {folder_path}")
    mat_files = [f for f in os.listdir(folder_path) if f.endswith(".mat")]
    
    total_samples_extracted = 0
    
    for file_idx, file in enumerate(mat_files):
        try:
            data = sio.loadmat(os.path.join(folder_path, file))
            key = next(k for k in data if not k.startswith('__'))
            signal = data[key]
            
            if signal.ndim != 2:
                print(f"⚠️ Skipping {file} due to wrong dimensions: {signal.shape}")
                continue
            
            # Basic signal validation
            if np.any(np.isnan(signal)) or np.any(np.isinf(signal)):
                print(f"⚠️ Skipping {file} due to NaN/Inf values")
                continue
            
            # Ensure exactly 19 channels
            signal = ensure_19_channels(signal)
            
            # Extract multiple windows from this signal
            windows = extract_overlapping_windows(signal, window_size=window_size, 
                                               overlap=overlap, min_windows=samples_per_file//2)
            
            # Limit to samples_per_file windows
            windows = windows[:samples_per_file]
            
            # Add original windows
            for window in windows:
                samples.append(window)
                labels.append(label)
                total_samples_extracted += 1
            
            # Add augmented versions for more variety
            n_augmentations = max(1, samples_per_file // 4)  # 25% augmented samples
            for i in range(min(n_augmentations, len(windows))):
                base_window = windows[i]
                augmented_samples = create_augmented_samples(base_window, n_augmentations=2)
                
                for aug_sample in augmented_samples[1:]:  # Skip original
                    samples.append(aug_sample)
                    labels.append(label)
                    total_samples_extracted += 1
                    
                    if total_samples_extracted >= samples_per_file * 2:  # Limit total per file
                        break
                
                if total_samples_extracted >= samples_per_file * 2:
                    break
            
        except Exception as e:
            print(f"❌ Error loading {file}: {e}")
            continue
        
        if (file_idx + 1) % 10 == 0:
            print(f"    Processed {file_idx + 1}/{len(mat_files)} files, extracted {total_samples_extracted} samples so far")
    
    print(f"✅ Loaded {len(samples)} EEG samples from {len(mat_files)} files in {folder_path}")
    print(f"    Average samples per file: {len(samples) / len(mat_files):.1f}")
    
    return samples, labels

# More robust neural clock simulation
def robust_neural_clock(signal, t_max=10.0, dt=0.01, tau=1.0, w_scale=10.0):
    """More robust neural clock simulation with better error handling"""
    try:
        n_channels = signal.shape[1]
        
        # Compute correlation matrix with more robust method
        corr = np.corrcoef(signal.T)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Ensure correlation matrix is positive semidefinite
        eigenvals, eigenvecs = np.linalg.eigh(corr)
        eigenvals = np.maximum(eigenvals, 1e-8)  # Ensure positive eigenvalues
        corr = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
        
        # Simple adjacency based on correlation threshold
        threshold = np.percentile(np.abs(corr), 60)
        adj_matrix = (np.abs(corr) > threshold).astype(float)
        
        # Compute degree matrix and normalized Laplacian
        degree = np.sum(adj_matrix, axis=1)
        degree = np.maximum(degree, 1e-8)  # Avoid division by zero
        D_inv_sqrt = np.diag(1.0 / np.sqrt(degree))
        L = np.eye(n_channels) - D_inv_sqrt @ adj_matrix @ D_inv_sqrt
        
        # Compute eigenvectors
        eigenvals, eigenvecs = np.linalg.eigh(L)
        
        # Project to top 5 modes
        avg_signal = np.mean(signal, axis=0)
        a0 = eigenvecs[:, :5].T @ avg_signal
        
        # Simulate dynamics
        n_modes = 5
        timesteps = int(t_max / dt)
        a = np.zeros((n_modes, timesteps))
        a[:, 0] = a0
        
        # Reduced coupling strength for stability
        W = w_scale * np.eye(n_modes) * 0.1
        I = np.ones(n_modes) * 0.1
        
        for t in range(1, timesteps):
            f = np.tanh(W @ a[:, t-1] + I)
            da = (-a[:, t-1] + f) / tau
            a[:, t] = a[:, t-1] + dt * da
            
            # Stability check
            if np.any(np.abs(a[:, t]) > 10):
                print(f"⚠️ Instability detected at t={t}, resetting...")
                a[:, t] = a0 * np.exp(-t * 0.001)  # Exponential decay fallback
        
        return a
        
    except Exception as e:
        print(f"⚠️ Neural clock simulation failed: {e}")
        # Return stable dummy trajectory
        timesteps = int(t_max / dt)
        t_array = np.linspace(0, t_max, timesteps)
        a = np.zeros((5, timesteps))
        
        # Create simple oscillatory patterns
        for i in range(5):
            freq = 0.1 * (i + 1)
            a[i, :] = np.sin(2 * np.pi * freq * t_array) * np.exp(-t_array * 0.1)
        
        return a

def robust_extract_clock_features(mode_traj, fs=100):
    """More robust clock feature extraction"""
    features = []
    
    for mode_idx, mode in enumerate(mode_traj):
        try:
            # Ensure mode is valid
            if len(mode) < 10 or np.all(mode == 0):
                # Use default features if mode is invalid
                features.extend([0.1, 0.1, 0.1])
                continue
            
            # Compute power spectrum
            freqs, power = periodogram(mode, fs=fs)
            
            # Ensure we have valid frequency data
            if len(freqs) < 2 or np.all(power == 0):
                features.extend([0.1, 0.1, 0.1])
                continue
            
            # Dominant frequency
            dom_freq = freqs[np.argmax(power)]
            dom_freq = np.clip(dom_freq, 0, fs/2)
            
            # Amplitude features
            mean_amp = np.mean(np.abs(mode))
            std_amp = np.std(mode)
            
            # Ensure features are finite
            dom_freq = dom_freq if np.isfinite(dom_freq) else 0.1
            mean_amp = mean_amp if np.isfinite(mean_amp) else 0.1
            std_amp = std_amp if np.isfinite(std_amp) else 0.1
            
            features.extend([dom_freq, mean_amp, std_amp])
            
        except Exception as e:
            print(f"⚠️ Feature extraction failed for mode {mode_idx}: {e}")
            # Use default features
            features.extend([0.1, 0.1, 0.1])
    
    return features

# Enhanced training function with confusion matrix plotting
def train_crossval_improved(X_ts, X_clock, y, num_folds=5, max_epochs=150, patience=25, batch_size=32):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
    all_scores, all_predictions, all_true_labels = [], [], []

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Confusion Matrices for Each Fold', fontsize=16)
    axes = axes.flatten()

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_ts, y)):
        print(f"\n🔁 Fold {fold+1}/{num_folds}")

        train_dataset = TensorDataset(X_ts[train_idx], X_clock[train_idx], y[train_idx])
        val_dataset = TensorDataset(X_ts[val_idx], X_clock[val_idx], y[val_idx])
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        def objective(trial):
            cnn_channels = trial.suggest_categorical("cnn_channels", [32, 64, 128])
            kernel_size = trial.suggest_int("kernel_size", 3, 9, step=2)
            gru_hidden = trial.suggest_categorical("gru_hidden", [64, 128, 256])
            mlp_hidden = trial.suggest_categorical("mlp_hidden", [32, 64, 128])
            learning_rate = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

            model = ImprovedEEGNet(cnn_channels=cnn_channels, kernel_size=kernel_size,
                                   gru_hidden=gru_hidden, mlp_hidden=mlp_hidden).to(device)

            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
            loss_fn_cls, loss_fn_rec = nn.CrossEntropyLoss(), nn.MSELoss()

            best_val_acc, epochs_no_improve = 0.0, 0
            for epoch in range(max_epochs):
                model.train()
                for batch_ts, batch_clock, batch_y in train_loader:
                    batch_ts, batch_clock, batch_y = batch_ts.to(device), batch_clock.to(device), batch_y.to(device)
                    logits, recon, cnn_target = model(batch_ts, batch_clock)
                    loss_cls = loss_fn_cls(logits, batch_y)
                    loss_rec = loss_fn_rec(recon, cnn_target)
                    alpha = 0.05 * (1 - epoch / max_epochs)
                    loss = loss_cls + alpha * loss_rec
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                model.eval()
                val_correct, val_total = 0, 0
                with torch.no_grad():
                    for batch_ts, batch_clock, batch_y in val_loader:
                        batch_ts, batch_clock, batch_y = batch_ts.to(device), batch_clock.to(device), batch_y.to(device)
                        logits, _, _ = model(batch_ts, batch_clock)
                        preds = torch.argmax(logits, dim=1)
                        val_correct += (preds == batch_y).sum().item()
                        val_total += batch_y.size(0)
                val_acc = val_correct / val_total
                scheduler.step(val_acc)

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                if epochs_no_improve >= patience:
                    break

            return best_val_acc

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=10, show_progress_bar=False)
        best_params = study.best_params
        print(f"✅ Best params for fold {fold+1}: {best_params}")

        # Retrain with best parameters
        model = ImprovedEEGNet(
            cnn_channels=best_params["cnn_channels"],
            kernel_size=best_params["kernel_size"],
            gru_hidden=best_params["gru_hidden"],
            mlp_hidden=best_params["mlp_hidden"]
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=best_params["lr"], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
        loss_fn_cls, loss_fn_rec = nn.CrossEntropyLoss(), nn.MSELoss()

        best_val_acc, epochs_no_improve = 0.0, 0
        for epoch in range(max_epochs):
            model.train()
            for batch_ts, batch_clock, batch_y in train_loader:
                batch_ts, batch_clock, batch_y = batch_ts.to(device), batch_clock.to(device), batch_y.to(device)
                logits, recon, cnn_target = model(batch_ts, batch_clock)
                loss_cls = loss_fn_cls(logits, batch_y)
                loss_rec = loss_fn_rec(recon, cnn_target)
                alpha = 0.05 * (1 - epoch / max_epochs)
                loss = loss_cls + alpha * loss_rec
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            model.eval()
            val_correct, val_total = 0, 0
            with torch.no_grad():
                for batch_ts, batch_clock, batch_y in val_loader:
                    batch_ts, batch_clock, batch_y = batch_ts.to(device), batch_clock.to(device), batch_y.to(device)
                    logits, _, _ = model(batch_ts, batch_clock)
                    preds = torch.argmax(logits, dim=1)
                    val_correct += (preds == batch_y).sum().item()
                    val_total += batch_y.size(0)
            val_acc = val_correct / val_total
            scheduler.step(val_acc)

            print(f"Epoch {epoch+1:3d} | Val Acc: {val_acc:.4f}")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"⏹️ Early stopping at epoch {epoch+1}")
                break

        # Final predictions and confusion matrix
        model.eval()
        fold_preds, fold_true = [], []
        with torch.no_grad():
            for batch_ts, batch_clock, batch_y in val_loader:
                batch_ts, batch_clock, batch_y = batch_ts.to(device), batch_clock.to(device), batch_y.to(device)
                logits, _, _ = model(batch_ts, batch_clock)
                preds = torch.argmax(logits, dim=1)
                fold_preds.extend(preds.cpu().numpy())
                fold_true.extend(batch_y.cpu().numpy())

        cm = confusion_matrix(fold_true, fold_preds)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[fold],
                    xticklabels=['Control', 'ADHD'], yticklabels=['Control', 'ADHD'])
        axes[fold].set_title(f'Fold {fold+1} (Acc: {best_val_acc:.3f})')
        axes[fold].set_xlabel('Predicted')
        axes[fold].set_ylabel('True')

        f1 = f1_score(fold_true, fold_preds)
        print(f"✅ Fold {fold+1} - Acc: {best_val_acc:.4f}, F1: {f1:.4f}")
        all_predictions.extend(fold_preds)
        all_true_labels.extend(fold_true)
        all_scores.append(best_val_acc)

    overall_cm = confusion_matrix(all_true_labels, all_predictions)
    sns.heatmap(overall_cm, annot=True, fmt='d', cmap='Greens', ax=axes[num_folds],
                xticklabels=['Control', 'ADHD'], yticklabels=['Control', 'ADHD'])
    axes[num_folds].set_title('Overall Confusion Matrix')
    axes[num_folds].set_xlabel('Predicted')
    axes[num_folds].set_ylabel('True')

    if num_folds == 5:
        fig.delaxes(axes[5])
    plt.tight_layout()
    plt.show()

    mean_score = np.mean(all_scores)
    std_score = np.std(all_scores)
    overall_f1 = f1_score(all_true_labels, all_predictions)
    print(f"\n📊 Final Results:")
    print(f"Average Accuracy: {mean_score:.4f} ± {std_score:.4f}")
    print(f"Overall F1 Score: {overall_f1:.4f}")

    from sklearn.metrics import classification_report
    print("\n📋 Classification Report:")
    print(classification_report(all_true_labels, all_predictions,
                                target_names=['Control', 'ADHD']))

    return mean_score, std_score

# Enhanced pipeline with more data extraction
def run_enhanced_pipeline(target_samples=2000, samples_per_file=10):
    print(f"🚀 Running enhanced pipeline targeting {target_samples} samples...")
    
    # Load data with enhanced preprocessing
    base_path = "Dataset10"
    folders = {
        'ADHD_part1': 1,
        'ADHD_part2': 1,
        'Control_part1': 0,
        'Control_part2': 0
    }
    
    all_signals, all_labels = [], []
    
    for folder, label in folders.items():
        folder_path = os.path.join(base_path, folder)
        signals, labels = enhanced_preprocess_group(folder_path, label, 
                                                  samples_per_file=samples_per_file)
        all_signals.extend(signals)
        all_labels.extend(labels)
    
    print(f"\n✅ All datasets loaded: {len(all_signals)} trials (all with 19 channels)")
    
    # Improved feature extraction with 5 modes
    lap_feats = improved_compute_laplacian_basis(all_signals, target_timesteps=256)
    
    if lap_feats.size == 0:
        print("❌ No valid Laplacian features computed")
        return 0.0, 0.0
    
    # Extract clock features with better error handling (5 modes = 15 features)
    clock_feats = []
    valid_indices = []
    
    for idx, sig in enumerate(lap_feats):
        try:
            clock_feat = robust_extract_clock_features(robust_neural_clock(sig))
            
            # Validate clock features (5 modes * 3 features = 15 features)
            if len(clock_feat) == 15 and np.all(np.isfinite(clock_feat)):
                clock_feats.append(clock_feat)
                valid_indices.append(idx)
            else:
                print(f"⚠️ Invalid clock features for sample {idx}: expected 15, got {len(clock_feat)}")
                
        except Exception as e:
            print(f"⚠️ Clock feature extraction failed for sample {idx}: {e}")
            continue
    
    if not clock_feats:
        print("❌ No valid clock features computed")
        return 0.0, 0.0
    
    # Keep only samples with valid clock features
    lap_feats = lap_feats[valid_indices]
    all_labels = [all_labels[i] for i in valid_indices]
    
    # Prepare data (5 modes, 256 timesteps)
    X_ts = np.stack([lap.T for lap in lap_feats])  # (N, modes=5, timesteps=256)
    X_clock = np.stack(clock_feats)  # (N, 15)
    y = np.array(all_labels)
    
    # Improved data cleaning
    # Remove samples with NaNs or extreme values
    ts_valid = ~np.isnan(X_ts).any(axis=(1, 2)) & np.isfinite(X_ts).all(axis=(1, 2))
    clock_valid = ~np.isnan(X_clock).any(axis=1) & np.isfinite(X_clock).all(axis=1)
    
    # Remove outliers (samples with values > 5 std from mean)
    ts_outliers = np.abs(X_ts - np.mean(X_ts, axis=0)) > 5 * np.std(X_ts, axis=0)
    ts_valid = ts_valid & ~ts_outliers.any(axis=(1, 2))
    
    clock_outliers = np.abs(X_clock - np.mean(X_clock, axis=0)) > 5 * np.std(X_clock, axis=0)
    clock_valid = clock_valid & ~clock_outliers.any(axis=1)
    
    valid_mask = ts_valid & clock_valid
    X_ts = X_ts[valid_mask]
    X_clock = X_clock[valid_mask]
    y = y[valid_mask]
    
    # Normalize features
    scaler_clock = StandardScaler()
    X_clock = scaler_clock.fit_transform(X_clock)
    
    # Convert to tensors
    X_ts_tensor = torch.tensor(X_ts, dtype=torch.float32)
    X_clock_tensor = torch.tensor(X_clock, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)
    
    print(f"\nFinal data shapes:")
    print(f"X_ts: {X_ts_tensor.shape} (modes=5, timesteps=256)")
    print(f"X_clock: {X_clock_tensor.shape} (15 features from 5 modes)")
    print(f"y: {y_tensor.shape}")
    print(f"Class distribution: {np.bincount(y)}")
    
    # Train model
    mean_acc, std_acc = train_crossval_improved(X_ts_tensor, X_clock_tensor, y_tensor, 
                                               num_folds=5, max_epochs=200, patience=30, batch_size=16)
    
    return mean_acc, std_acc

# Run the improved pipeline
if __name__ == "__main__":
    mean_acc, std_acc = run_enhanced_pipeline()