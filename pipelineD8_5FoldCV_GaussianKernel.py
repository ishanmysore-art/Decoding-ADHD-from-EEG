# Importing libraries
import torch.nn as nn
import torch.nn.functional as F
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np
import scipy.io as sio
import networkx as nx
from scipy.signal import periodogram
import warnings
import torch
from sklearn.metrics import precision_score, recall_score, f1_score, fbeta_score, roc_curve, auc, RocCurveDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
warnings.filterwarnings('ignore')

# 1. CNN Model
class EEG_1DCNN(nn.Module):
    """
    Purpose: ___init___ defines the CNN class to capture the short-term bursts
    in_channels : # of input channels of EEG electrodes
    out_channels: # of filters (weighted vectors to detect temporal patterns from the EEG data)
    kernel_size: # of samples each filter visits over the signal
    """
    def __init__(self, in_channels, out_channels, kernel_size):
        super(EEG_1DCNN, self).__init__() # Initializes constructor of the parent class
        self.conv1 = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2  # Ensures the convolution is the same padding for input and output
        )
        self.relu = nn.ReLU() #ReLU activation to introduce nonlinearity to capture any immediate patterns

    def forward(self, x):
        """
        forward defines how CNN accepts the data
        x : EEG input of the CNN
        """
        # Applies the 1D convolution from ___init___, uses filters to detect local patterns of each channel
        x = self.conv1(x)
        x = self.relu(x) #Applies the ReLU to filter the data, removing all negative values
        return x #Returns EEG output after passing through CNN model


# 2. EEG_GRU
# Purpose: Model temporal dynamics in sequential EEG data across time using a GRU-based recurrent layer.
class EEG_GRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1):
        """
        Constructor
        Purpose: Initializes the GRU module
        Parameters: input_size (int): Number of input features per time step
                    hidden_size (int): Size/dimensionality of hidden state vector of GRU
                    num_layers (int): Number of stacked GRU layers (default=1)
        Returns: None (constructor)
        """
        super(EEG_GRU, self).__init__()

        # GRU: Gated Recurrent Unit to capture sequential dependencies in EEG signal
        # Input shape: (batch_size, seq_len, input_size)
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            #Ensures input/output are shaped as (batch, time, features)
            #not (time, batch, features); batch is first dimension of input
            batch_first=True
        )

    def forward(self, x):
        """
        Purpose: defines how input data flows through GRU through forward pass of network
        Parameters: x (Tensor): input tensor of shape (batch_size, seq_len, input_size)
                    representing batch of EEG sequences
        Returns: output (Tensor): Output tensor sequence of shape (batch_size, seq_len, hidden_size)
                    representing GRU outputs at every time step
        """
        ##Applies GRU to input x, output: GRU output at each time step,
        # h_n: final hidden state from last time step (ignored for return statement)
        output, h_n = self.gru(x)
        return output #returns full sequence of GRU outputs to be used by subsequent layers

# 3. Koopman Linearization
class KoopmanLinear(nn.Module):
    """
    Purpose: ___init___ defines the Koopman Operator Class to reduce the data's noise
    hidden_size : the dimension of the noisy neural space being passed through
    """
    def __init__(self, hidden_size):
        super(KoopmanLinear, self).__init__() # Initializes the constructor of the parent class
        #Takes the matrix space and multiplies it by the state vector
        #to produce next state without any bias to perform a linear transform
        self.K = nn.Linear(hidden_size, hidden_size, bias=False)
    """
    forward pass of the Koopman operator
    x: network layer output of the GRU
    """
    def forward(self, x):
        return self.K(x) # Returns the linear layer of x by computing a matrix multiplication with a matrix K

# 4. EEGDecoder
# Purpose: Map the latent temporal representations (from GRU/Koopman)
#           back to original EEG space for reconstruction or interpretability.
class EEGDecoder(nn.Module):
    def __init__(self, hidden_size, original_feature_size):
        """
        Constructor
        Purpose: Initializes decoder layer that transforms latent representations
                    back to EEG signal space
        Parameters: hidden_size (int): Dimensionality of latent state (from GRU/Koopman model)
                    original_feature_size (int): Target dimensionality
                        of original EEG input (usually # of EEG channels)
        Returns: None (constructor)
        """
        super(EEGDecoder, self).__init__() #initializes base PyTorch nn.Module

        #defines fully connected linear layer to transform each latent time step from hidden_size
        # -> original_feature_size (maps latent features back to EEG channel space)
        self.decoder = nn.Linear(hidden_size, original_feature_size)

    def forward(self, x):
        """
        Purpose: Defines how input latent features are transformed into reconstructed EEG signals
        Parameters: x (Tensor): Latent feature sequence of shape (batch_size, seq_len, hidden_size)
        Returns: self.decoder(x) (Tensor): Reconstructed EEG-like features
                    of shape (batch_size, seq_len, original_feature_size)
        """
        #Applies linear decoder across all time steps and batches to produce reconstructed EEG signals
        return self.decoder(x)


# 5. MLPClassifier
class MLPClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes=2):
        """
        input_size: # of dimensions of input data
        hidden_size : # of neurons in the hidden layer
        num_classes = 2 : 2 output classes for binary classification
        """
        super(MLPClassifier, self).__init__() # Initializes the constructor of the parent class
        self.fc1 = nn.Linear(input_size, hidden_size) # Transforms vectors of size input_size to hidden_size for first layer
        self.relu = nn.ReLU() # Introduces non-linearity
        self.fc2 = nn.Linear(hidden_size, num_classes) # Transforms vector of size input_size to hidden_size for second layer

    def forward(self, x):
        """
        forward defines forward pass of the MLP Classifier
        x : final GRU outputs being passed into the MLP
        """
        x = self.fc1(x)  # Passes input to first layer
        x = self.relu(x) # Introduces non-linearity
        x = self.fc2(x)  # Passes input to second layer
        return x

# ---------------------------
# Gaussian Smoother (fixed kernel)
# ---------------------------
class GaussianSmoother(nn.Module):
    def __init__(self, kernel_size=9, sigma=2.0):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd"
        xs = np.arange(kernel_size) - kernel_size // 2
        kernel = np.exp(-0.5 * (xs / sigma) ** 2)
        kernel = kernel / kernel.sum()
        kernel = torch.tensor(kernel, dtype=torch.float32).view(1, 1, kernel_size)
        self.register_buffer("kernel", kernel)

    def forward(self, x):
        # x: (batch, seq_len, features)
        x_t = x.permute(0, 2, 1)  # (batch, features, seq_len)
        k = self.kernel.repeat(x_t.shape[1], 1, 1)
        out = F.conv1d(x_t, k, padding=self.kernel.shape[-1] // 2, groups=x_t.shape[1])
        return out.permute(0, 2, 1)  # back to (batch, seq_len, features)


# ---------------------------
# Model with ablation modes
# ---------------------------
class AblationEEGNet(nn.Module):
    def __init__(self,
                 modes=2,
                 cnn_channels=32,
                 cnn_kernel=7,
                 gru_hidden=64,
                 gru_layers=1,
                 mlp_hidden=128,
                 num_classes=2,
                 koopman_mode="gaussian",   # "koopman", "gaussian", or "none"
                 gaussian_kernel=9,
                 gaussian_sigma=2.0):
        super().__init__()
        self.koopman_mode = koopman_mode

        # CNN feature extractor
        self.conv1 = nn.Conv1d(in_channels=modes, out_channels=cnn_channels,
                               kernel_size=cnn_kernel, padding=cnn_kernel//2)
        self.conv2 = nn.Conv1d(in_channels=cnn_channels, out_channels=cnn_channels,
                               kernel_size=5, padding=2)
        self.relu = nn.ReLU()

        # GRU
        self.gru = nn.GRU(input_size=cnn_channels, hidden_size=gru_hidden,
                          num_layers=gru_layers, batch_first=True, bidirectional=True)
        self.gru_out_size = gru_hidden * 2

        # Koopman / Gaussian / None
        if koopman_mode == "koopman":
            self.koopman = nn.Linear(self.gru_out_size, self.gru_out_size, bias=False)
        elif koopman_mode == "gaussian":
            self.smoother = GaussianSmoother(kernel_size=gaussian_kernel, sigma=gaussian_sigma)

        # Decoder for optional reconstruction loss
        self.decoder = nn.Linear(self.gru_out_size, cnn_channels)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(self.gru_out_size, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(mlp_hidden, num_classes)
        )

    def forward(self, x):
        # CNN
        cnn_out = self.relu(self.conv1(x))
        cnn_out = self.relu(self.conv2(cnn_out))  # (batch, channels, timesteps)

        # GRU
        rnn_in = cnn_out.permute(0, 2, 1)         # (batch, timesteps, channels)
        rnn_out, _ = self.gru(rnn_in)

        # Koopman / Gaussian / None
        if self.koopman_mode == "koopman":
            processed = self.koopman(rnn_out) + rnn_out
        elif self.koopman_mode == "gaussian":
            processed = self.smoother(rnn_out)
        else:
            processed = rnn_out

        # Decoder + classifier
        recon = self.decoder(processed)
        pooled = processed.mean(dim=1)            # temporal mean pooling
        logits = self.classifier(pooled)

        return logits, recon, rnn_out

        

# ---------------------------------------------------
# train_crossval: K-Fold Cross-Validation Training Loop
#
# Performs model training and evaluation using k-fold splits.
# Trains an EEGNet model on EEG data with classification + reconstruction losses.
#
# Inputs:
#   - X: Input tensor of shape (N, modes, timesteps), EEG data for N samples
#   - y: Label tensor of shape (N,), integer class labels for each sample
#   - num_folds: Number of folds for cross-validation (default=5)
#
# Outputs:
#   - Prints training losses per epoch per fold
#   - Prints validation accuracy per fold
#   - Displays confusion matrix heatmaps for each fold
#   - Prints average accuracy across all folds at end
# ---------------------------------------------------
def train_crossval_ablation(X, y, koopman_mode="gaussian",
                            epochs=200, batch_size=64, lr=1e-3,
                            device=None, n_splits=5):
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    results = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\nFold {fold+1}/{n_splits} | Mode = {koopman_mode}")

        model = AblationEEGNet(modes=X.shape[1],
                               koopman_mode=koopman_mode).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn_cls = nn.CrossEntropyLoss()
        loss_fn_rec = nn.MSELoss()

        x_train, y_train = X[train_idx].to(device), y[train_idx].to(device)
        x_val, y_val = X[val_idx].to(device), y[val_idx].to(device)

        for epoch in range(epochs):
            print(f" Epoch {epoch+1}/{epochs}")
            model.train()
            perm = torch.randperm(len(x_train))
            for i in range(0, len(perm), batch_size):
                idx = perm[i:i+batch_size]
                xb, yb = x_train[idx], y_train[idx]
                logits, recon, _ = model(xb)
                loss_cls = loss_fn_cls(logits, yb)
                loss_rec = loss_fn_rec(recon, torch.zeros_like(recon))
                loss = loss_cls + 0.01 * loss_rec

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            logits, _, _ = model(x_val)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            y_true = y_val.cpu().numpy()

        recall = recall_score(y_true, preds, average="binary")
        results.append(recall)
        print(f" Fold {fold+1} Recall = {recall:.3f}")

    mean_recall = np.mean(results)
    print(f"\nMean Recall ({koopman_mode}): {mean_recall:.3f}")
    return mean_recall

# Step 1: Preprocessing

def preprocess_group(data_array, group_type):
    '''
    Purpose: Load EEG trials from specific subject group (ex. FADHD, MC, etc.),
                filter out any known corrupt samples, and label for classification
    Parameters: data_array (np.ndarray): 3D array from .mat file, shape: (1, num_tasks),
                    each task contains EEG data for multiple subjects
                group_type (str): Subject group name
    Returns: samples (list[np.ndarray]): List of EEG samples, shape: (channels, timepoints)
             labels (list[int]): List of binary labels, 1 if ADHD group, 0 if control
    '''
    samples, labels = [], [] #Initializes empty lists to store EEG trials and corresponding labels
    print(f"\n📂 Loading group: {group_type}") #Prints which subject group is currently being loaded
    #Iterates through each task in the group (controlled experiments)
    for task_idx in range(data_array.shape[1]):
        #Retrieves EEG data for given task, shape: (subjects, channels, time)
        task_data = data_array[0, task_idx]
        print(f"  └ Task {task_idx+1}: {task_data.shape[0]} subjects") #Displays # of subjects for that task
        for subj_idx in range(task_data.shape[0]): #Iterates through each subject in current task
            #Skips subject 7 in FADHD due to stated corruption
            if group_type == 'FADHD' and subj_idx == 6:
                print("    ⚠️ Skipping corrupted subject 7")
                continue
            signal = task_data[subj_idx, :, :] #Extracts EEG signal matrix for subject, shape: (channels, time)
            samples.append(signal) #Stores EEG sample signal in samples list
            labels.append(1 if 'ADHD' in group_type else 0) #Appends label if group name contains "ADHD"
    print(f"✅ Loaded {len(samples)} EEG trials from {group_type}") #Prints number of trials loaded
    return samples, labels #Returns data and labels

# Step 2: Laplacian Eigenmode Projection

def compute_laplacian_basis(eeg_data, target_timesteps=256):
    '''
    Purpose: Project each EEG sample (wth 2 samples) into Laplacian eigenmode space
    Parameters: eeg_data (list[np.ndarray]): EEG data, array shape: (timesteps, 2)
                target_timesteps (int): ensures uniform length via truncation/padding
    Returns: features (np.ndarray): each signal expressed in Laplacian eigenmode space
                                    shape: (N, target_timesteps, 2)
    '''
    print("\n🔍 Computing Laplacian eigenmode features...") #Print processes
    features = [] #initialize output list

    for idx, signal in enumerate(eeg_data): #Iterate through EEG samples
        signal = np.asarray(signal) #ensure they're NumPy arrays

        # Ensure shape is (timesteps, 2) to match shape of data
        if signal.ndim != 2 or signal.shape[1] != 2:
            #skips samples that don't have exactly 2 channels
            print(f"⚠️ Skipping sample {idx} due to shape: {signal.shape}")
            continue

        #Truncate or pad time dimension to ensure consistent length
        timesteps = signal.shape[0]
        if timesteps > target_timesteps:
            signal = signal[:target_timesteps]
        elif timesteps < target_timesteps:
            pad_width = target_timesteps - timesteps
            pad = np.zeros((pad_width, 2))
            signal = np.vstack([signal, pad])

        #Create 2-node graph using correlation between 2 EEG channels as edge weight
        corr = np.corrcoef(signal[:, 0], signal[:, 1])[0, 1]
        G = nx.Graph()
        G.add_edge(0, 1, weight=corr)

        #Compute normalized Laplacian matrix and its eigenvectors (2x2)
        L = nx.normalized_laplacian_matrix(G).todense()
        _, eigvecs = np.linalg.eigh(L)  # shape: (2, 2)

        #Project time series onto eigenbasis
        projected = signal @ eigvecs  # shape: (T, 2)
        #Store result
        features.append(projected)    # do NOT flatten here

        #Print progress every 100 samples
        if idx % 100 == 0:
            print(f"    Processed {idx + 1}/{len(eeg_data)} samples")

    features = np.stack(features)  #Convert list to array (N, target_timesteps, 2)
    return features

# Step 3: Wilson-Cowan Simulation in Mode Space

def simulate_neural_clock(signal, t_max=10.0, dt=0.01, tau=1.0, w_scale=20.0):
    '''
    Purpose: simulates time-evolving neural activity in Laplacian mode space
                using Wilson-Cowan nonlinear dynamics
    Parameters: signal (np.ndarray): EEG signal, shape: (timesteps, 2)
                t_max (float): duration of simulation in seconds (default=10.0)
                dt (float): integration step size (default=0.01)
                tau (float): time constant - how quickly modes evolve (default=1.0)
                w_scale (float): scaling factor for weight matrix (default=20.0)
    Returns: a (np.ndarray): simulated trajectory, shape (2, timesteps)
    '''
    #Construct correlation graph and compute Laplacian eigenvectors
    G = nx.Graph() #Empty graph to represent 2 EEG channels

    #Adds weighted edge between 2 channels based on Pearson correlation coefficient
    #Captures functional connectivit
    G.add_edge(0, 1, weight=np.corrcoef(signal[:, 0], signal[:, 1])[0, 1])
    #Computes normalized Laplacian matrix of graph as 2x2 matrix
    L = nx.normalized_laplacian_matrix(G).todense()
    #Computes eigenvalues and eigenvectors of Laplacian and stores eigenvectors here
    #shape: (2, 2)
    _, eigvecs = np.linalg.eigh(L)

    #Initial state in channel space
    avg_signal = np.mean(signal, axis=0) #Avg signal over time -> single vector (2 values)
    #a0 = vector of mode activations, length = 2
    a0 = np.dot(avg_signal, eigvecs) #Projects avg signal into eigenmode space

    n_modes = len(a0) #Number of eigenmodes = 2
    timesteps = int(t_max / dt) #Total # of simulation steps based on desired time resolution

    #initialize state matrix a to store each mode's trajectory over time
    a = np.zeros((n_modes, timesteps))
    a[:, 0] = a0 #sets initial value of each mode at time t=0

    #Create diagonal weight matrix, represents self-recurrent excitation of each mode
    #Scale controls nonlinearlity
    W = w_scale * np.eye(n_modes)
    I = np.ones(n_modes) * 0.5 #Constant bias input added to each mode throughout simulation

    for t in range(1, timesteps): #Iterates through time steps (Euler integration)
        #Computes nonlinear activation function (tanh) for each mode
        #Uses previous state
        f = np.tanh(W @ a[:, t-1] + I)
        da = (-a[:, t-1] + f) / tau #Change n activity according to W-C diff eq
        a[:, t] = a[:, t-1] + dt * da #Updates state using Euler's method

    return a #Returns complete time series of each mode's activity

# Step 4: Extract Neural Clock Features

def extract_clock_features(mode_traj, fs=100):
    '''
    Purpose: extracts three features from each mode's simulated trajectory:
                dominant frequency, mean amplitude, amplitude variability
    Parameters: mode_traj (np.ndarray): simulated dynamics in Laplacian mode space,
                    shape: (n_modes, timesteps)
                fs (int): sampling frequency used for periodogram (default=100 Hz)
    Returns: features (list[float]): For each mode:
                    [dominant_freq, mean_amp, std_amp] -> total size: 3 x n_modes
    '''
    features = []  #Initializes output list of features
    for mode in mode_traj:  #Iterates over each eigenmode
        #Compute power spectral density of mode using periodogram method
        freqs, power = periodogram(mode, fs=fs)
        dom_freq = freqs[np.argmax(power)] #Finds frequency with highest power
        mean_amp = np.mean(np.abs(mode)) #Computes mean amplitude over time
        std_amp = np.std(mode) #Standard deviation of signal (amplitude variability)
        features.extend([dom_freq, mean_amp, std_amp]) #appends three features of mode
    return features #returns full feature vector (length = 3 x n_modes)

# Full Pipeline
def run_pipeline():
    '''
    Purpose: runs entire pipeline:
                Loads EEG data, preprocesses, projects into Laplacian space,
                simulates neural clocks, extracting features, reshapes data,
                trains model
    Parameters: None
    Returns: None
    '''
    #1. Load EEG datasets

    #Loads each .mat file and extracts relevant matrix from it and stores in dictionary
    print("🚀 Loading all EEG groups...")
    data_dict = {
        'FC': sio.loadmat("FC.mat")['FC'],
        'MC': sio.loadmat("MC.mat")['MC'],
        'FADHD': sio.loadmat("FADHD.mat")['FADHD'],
        'MADHD': sio.loadmat("MADHD.mat")['MADHD']
    }

    #2. Preprocesses all groups

    #Aggregates all samples/labels into single lists
    all_signals, all_labels = [], []
    for group_name, group_data in data_dict.items():
        signals, labels = preprocess_group(group_data, group_name)
        all_signals.extend(signals)
        all_labels.extend(labels)

    #3. Laplacian Projection

    print(f"\n✅ All datasets loaded and preprocessed.")
    print(f"📊 Total samples: {len(all_signals)}")
    print(f"🧠 Example sample shape: {all_signals[0].shape}")

    print(f"\n📊 Total EEG trials: {len(all_signals)}")

    #Projects all signals into Laplacian eigenmode space
    lap_feats = compute_laplacian_basis(all_signals)
    lengths = [len(f) for f in lap_feats]
    print("Unique feature lengths:", set(lengths))

    #4. Simulate clocks and extract features

    #Simulates neural clock for each sample and extracts spectral features
    print("\n🧠 Simulating neural clocks...")
    clock_feats = [extract_clock_features(simulate_neural_clock(sig)) for sig in all_signals]

    #Concatenates Laplacian-projected time series and clock features
    #into single feature vector per sample
    combined_feats = [np.concatenate([lap.flatten(), clock]) for lap, clock in zip(lap_feats, clock_feats)]
    print(f"📐 Feature vector shape: {combined_feats[0].shape}")

    # ✨ NEW: Prepare input tensors for train_crossval
    print("\n🧹 Preparing tensors for training...")

    #5. Prepare tensors for training

    #Converts feature vectors and labels into arrays
    X = np.stack(combined_feats)                          # Shape: (N, F)
    y = np.array(all_labels)                              # Shape: (N,)

    #Filters out samples that contains NaN
    nan_mask = ~np.isnan(X).any(axis=1)
    X = X[nan_mask]
    y = y[nan_mask]
    print(f"Removed {len(combined_feats) - len(X)} rows due to NaNs")

    #6. Reshape for model input

    # Final model

    # Reshape to match model expectation (batch, modes, timesteps)
    # Let's assume we know the number of Laplacian modes and clock timesteps
    # For example, if Lap = 2D, and clock features = 3 per mode for M modes
    N = X.shape[0]
    try:
        M = 2  # ← Number of Laplacian modes (adjust if different)
        T = int(X.shape[1] // M)
        X_tensor = torch.tensor(X, dtype=torch.float32).reshape(N, M, T)
    except Exception as e:
        raise ValueError(f"Failed to reshape features. Check feature shape and mode count. Error: {e}")

    #Converts labels to PyTorch tensor
    y_tensor = torch.tensor(y, dtype=torch.long)

    #7. Train model

    #Log final shapes and begin training using K-fold cross-validation
    print("X shape:", X.shape)  # Should be (N, F)
    print("X_tensor shape:", X_tensor.shape)  # (N, M, T)
    print("y labels:", np.bincount(y))
    # ✨ Call training function
    print("\n🤖 Training model using K-fold cross-validation...")
    train_crossval_ablation(X_tensor, y_tensor, koopman_mode="gaussian", epochs=200, batch_size=64)


    from sklearn.model_selection import train_test_split
    X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
        X_tensor, y_tensor, test_size=0.2, random_state=42, stratify=y_tensor
    )

    # 2. Train a single "Final Model" instance for the experiment
    print("\n🎓 Training final model instance for Data Length Experiment...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    final_model = AblationEEGNet(modes=X_train_t.shape[1], koopman_mode="gaussian").to(device)
    optimizer = torch.optim.Adam(final_model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    # Short training loop for the demonstration
    final_model.train()
    for epoch in range(200): # 50 epochs is usually enough to see the trend
        logits, _, _ = final_model(X_train_t.to(device))
        loss = loss_fn(logits, y_train_t.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # 3. CALL THE EXPERIMENT METHOD
    # This uses the held-out X_test_t to see how accuracy drops with length
    run_data_length_experiment(final_model, X_test_t.to(device), y_test_t.to(device))

    # [Existing Random Forest Baseline Code...]
    print("\n🌲 Running Random Forest Baseline...")

def run_data_length_experiment(model, X_test, y_test, total_seconds=5.0):
    """
    Slices the test data into smaller temporal segments and evaluates model accuracy.
    """
    model.eval()
    durations = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]  # Seconds to test
    accuracies = []
    
    # Calculate how many timesteps represent 1 second
    # Based on your target_timesteps of 256 for 5 seconds
    steps_per_sec = X_test.shape[2] / total_seconds 
    
    print("\n--- Starting Data Length Experiment ---")
    
    for sec in durations:
        # Calculate the slice index
        end_idx = int(sec * steps_per_sec)
        
        # Slice the temporal dimension (dim 2: [batch, modes, timesteps])
        X_slice = X_test[:, :, :end_idx]
        
        with torch.no_grad():
            logits, _, _ = model(X_slice)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            acc = accuracy_score(y_test.cpu().numpy(), preds)
            accuracies.append(acc)
            print(f"Window: {sec}s | Timesteps: {end_idx} | Accuracy: {acc:.4f}")

    # Plotting the results
    plt.figure(figsize=(8, 5))
    plt.plot(durations, accuracies, marker='o', linestyle='-', color='b', linewidth=2)
    plt.title("ADHD Detection Accuracy vs. Window Length", fontsize=14)
    plt.xlabel("Window Length (seconds)", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.xticks(durations)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Identify the "Cliff"
    for i in range(len(accuracies)-1):
        drop = accuracies[i] - accuracies[i+1]
        if drop > 0.15: # Threshold for a "sharp" drop
            plt.annotate(f'Performance Cliff', 
                         xy=(durations[i+1], accuracies[i+1]), 
                         xytext=(durations[i+1]+0.5, accuracies[i+1]-0.1),
                         arrowprops=dict(facecolor='red', shrink=0.05))
            print(f"⚠️ Performance cliff detected between {durations[i]}s and {durations[i+1]}s")

    plt.show()

# To run this in your pipeline, you would extract the best model from 
# your cross-validation or use a single train/test split:
# run_data_length_experiment(trained_model, X_tensor_test, y_tensor_test)

# Run the full pipeline
if __name__ == "__main__":
    run_pipeline()