from sklearn.ensemble import RandomForestClassifier
import torch.nn as nn
import torch.nn.functional as F
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, fbeta_score, roc_curve, auc, RocCurveDisplay, confusion_matrix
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
import pandas as pd
from scipy.ndimage import gaussian_filter1d
warnings.filterwarnings('ignore')

device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu') # Chooses the best device to apply PyTorch operations and make training faster

class ImprovedEEGNet(nn.Module):
    def __init__(self, cnn_channels=64, kernel_size=5, gru_hidden=128, mlp_hidden=64, modes=7, timesteps=256):
        """
        Purpose: creates a constructor to initialize layers of the ImprovedEEGNet
        Parameters:
            cnn_channels (int): # of output output channels from CNN layers
            kernel_size (int): # kernel size used in 3rd CNN layer
            gru_hidden (int): hidden size for the GRU
            mlp_hidden (int): hidden layer size in the MLP
            modes (int): # of EEG electrodes
            timesteps (int): # of input time series per mode
        """
        super(ImprovedEEGNet, self).__init__() # Calls the consturctor of the parent ImprovedEEGNet class to apply the parameters

        self.conv1 = nn.Conv1d(modes, cnn_channels//2, kernel_size=3, padding=1) # Performs the first 1D convolution with a kernel size of 3 to capture temporal patterns
        self.conv2 = nn.Conv1d(modes, cnn_channels//2, kernel_size=7, padding=3) # Performs the second 1D convolution with a wider kernel to capture broad temporal patterns
        self.conv3 = nn.Conv1d(cnn_channels, cnn_channels, kernel_size=kernel_size, padding=kernel_size//2) # Performs the third 1D convolution to merge the previous 2 layers

        self.bn1 = nn.BatchNorm1d(cnn_channels) # Applies batch normalization to stabilize training  after conv3
        self.bn2 = nn.BatchNorm1d(cnn_channels) # Applies batch normalization to stablize training after the decoder
        self.dropout1 = nn.Dropout(0.2) # Applies dropout to prevent overfitting by zeroing 20 percent of activations
        self.dropout2 = nn.Dropout(0.3) # Applies dropout to prevent overfitting by zeroing 20 percent of activations

        self.attention = nn.MultiheadAttention(embed_dim=cnn_channels, num_heads=8, batch_first=True) # Uses the multu-head self attention mechanism to learn patterns across time steps with parallel attention

        self.gru = nn.GRU( # Creating an instance of the GRU and assigning it to self.gru
            input_size=cnn_channels, # The number of features at each time step matches the CNN channel outputs
            hidden_size=gru_hidden, # The memory of the GRU equals to the umber of hidden units in each cell
            num_layers=2, # The GRU will contain 2 layers
            dropout=0.2, # Randomly zeroes 20 percent of the hidden units' outputs
            batch_first=True, # Tensors follow the format (batch_size, sequence_length, input_size)
            bidirectional=True # One GRU reads sequence forward while other reads it backward to capture past/future context
        )

        self.koopman = nn.Linear(gru_hidden * 2, gru_hidden * 2, bias=False) # Applies Koopman linear transform and maps the GRU output of size gru_hidden *2
        self.koopman_norm = nn.LayerNorm(gru_hidden * 2) # Applies layer normalization

        self.decoder = nn.Linear(gru_hidden * 2, cnn_channels) # Transforms the Koopman output back into the CNN space

        self.classifier = nn.Sequential( # MLP is implemented from using nn.Sequential to map the Koopman representation to binary output
            nn.Linear(gru_hidden * 2, mlp_hidden * 2), # Expands the vector size to mlp_hidden * 2in the first linear layer
            nn.LayerNorm(mlp_hidden * 2), # Applies layer normalization aftr the linear transform
            nn.ReLU(), # Activates the ReLU to add non-linearity
            nn.Dropout(0.3), # Zeroes 30 percent of neurons to prevent overfitting
            nn.Linear(mlp_hidden * 2, mlp_hidden), # Compresses the size down to mlp_hidden in the second linear layer
            nn.LayerNorm(mlp_hidden), # Applies layer normalization aftr the linear transform
            nn.ReLU(), # Activates the ReLU to add non-linearity
            nn.Dropout(0.2), # Zeroes 20 percent of neurons to prevent overfitting
            nn.Linear(mlp_hidden, 2) # Outputs the tensor shape (batchsize, 2) for binary classification
        )

        self.feature_fusion = nn.Linear(gru_hidden * 2 + modes * 3, gru_hidden * 2) # Defines the final connected layer, the input dimnsion is the gru_hidden*2 + modes *3  and the output dimension is gru_hidden * 2

    def forward(self, x, clock_features=None):
        """
        Purpose: to take the EEG time series input and process it through the CNN+GRU hybrid model and Koopman operators while fusing it with clock signals to produce logits
        Parameters:
            x (torch.Tensor): the main input, the EEG timeseries data
            clock_features (torch.Tensor): temporal context
        """
        conv1_out = F.relu(self.conv1(x)) # Applies the first conv layer to x to capture temproal feautures as well as ReLU to introduce non-linearity
        conv2_out = F.relu(self.conv2(x)) # Similiar to previous line but with using conv2 to capture broader temporal context
        cnn_out = torch.cat([conv1_out, conv2_out], dim=1) # Concatenates the outputs of the convolution along the channel dimension = 1
        cnn_out = F.relu(self.bn1(self.conv3(cnn_out))) # Passes the result through the third convolution
        cnn_out = self.dropout1(cnn_out) # Applies the 20 percent dropout on the training elements

        cnn_target = cnn_out.permute(0, 2, 1)  # Reorders the timesteps and channels for GRU input

        attn_out, _ = self.attention(cnn_target, cnn_target, cnn_target) # Applies the multi-head self attention
        attn_out = attn_out + cnn_target  # Adds the original input to the attention input to preserve original information

        rnn_out, _ = self.gru(attn_out) # Passes the sequence into the bidirectional GRU
        rnn_out = self.dropout2(rnn_out) # Applies the 30 percent dropout on the training elements

        koopman_out = self.koopman(rnn_out) # Applies the Koopman linear transform on the GRU output
        koopman_out = self.koopman_norm(koopman_out + rnn_out) # Adds the rnn_out to the transformed output and conputes the layer normalization

        reconstructed = self.decoder(koopman_out) # Passes the output back through the decoder to map it back to the CNN feauture space

        final_state = koopman_out[:, -1, :] # Extracts the last time step of the output
        avg_state = torch.mean(koopman_out, dim=1) # Averages all the time steps for each feauture to capture the overall trend
        combined_state = final_state + avg_state # Adds the short term and long term temporal information


        if clock_features is not None:
            combined_state = self.feature_fusion(torch.cat([combined_state, clock_features], dim=1)) # The feature fusion with clock features if provided

        logits = self.classifier(combined_state) # Uses the MLP on the combined state to produce the logits

        return logits, reconstructed, cnn_target # Returns the final prediction scores, the decoder ouput, and CNN feautures before attention

def augment_signal(signal, augment_type='noise', noise_level=0.05):
    """
    Purpose: To apply data augumenttion to the EEG data
    Parameters:
        signal (np.ndarray) : the EEG time series (timesteps, channels)
        augment_type (str) : applies noise augmentation
        noise_level (float) : standard deviation of Gaussian noise
    """

    augmented = signal.copy() # Creates a copy of the input signal (prevents the original from being modified)

    if augment_type == 'noise': # Checks if the augment_type is noise
        noise = np.random.normal(0, noise_level, signal.shape) # If so, it adds random noise sampled from a mean of 0, standard deviation = noise_level, and shape=signal -> mimics sensor noise
        augmented = signal + noise # Increases the noise of inputs

    elif augment_type == 'scale': # Checks if the augment_type is scale
        scale_factor = np.random.uniform(0.8, 1.2) # Multiplies the signals by a random scaling factor between 0.8 and 1.2
        augmented = signal * scale_factor

    elif augment_type == 'shift': # Checks if the augment_type is shift
        shift_amount = np.random.randint(-20, 21) # Shifts the signal forward/backward along time axis by an amount between -20 and 20 samples
        augmented = np.roll(signal, shift_amount, axis=0) # Shift is circulr (simulates temporal misalignment)

    elif augment_type == 'smooth': # Checks if the augment_type is smooth
        sigma = np.random.uniform(0.5, 2.0) # Chooses a random Gaussian filer of width between 0.5 to 2.0
        for ch in range(signal.shape[1]): # Iterates through each channel to apply 1D Gaussian smoothing
            augmented[:, ch] = gaussian_filter1d(signal[:, ch], sigma=sigma) # Reduces the high-frequency noise

    elif augment_type == 'channel_dropout': # Checks if the augment_type is channel_dropout
        # Randomly selects 1 to 3 channels to zero
        n_dropout = np.random.randint(1, 4)
        dropout_channels = np.random.choice(signal.shape[1], n_dropout, replace=False)
        augmented[:, dropout_channels] = 0

    return augmented # Returns the modified version of the signal

def extract_overlapping_windows(signal, window_size=256, overlap=0.5, min_windows=3):
    """
    Purpose: splits a the signal into overlapping windows to apply the sliding-window analysis
    Parameters:
        signal (np.darray): input signal of shape
        window_size (int) : time step length of each window
        overlap (float) : fractional overlap between windows
        min_windows (int) : # of windows to return (minimum )
    """
    if signal.shape[0] < window_size: # Checks if the input signal is shorter than the window size
        pad_size = window_size - signal.shape[0] # Pads the signal to make it long enough
        signal = np.pad(signal, ((0, pad_size), (0, 0)), mode='reflect') # Mirrors the signal by uisng the reflect mode

    step_size = int(window_size * (1 - overlap)) # Computes the step size for the window to find how many time points to move the window forward
    windows = [] # Creates an empty list to store extracted windows

    for start in range(0, signal.shape[0] - window_size + 1, step_size): # Iterates from the first window to the last
        end = start + window_size # Increments by step_size
        windows.append(signal[start:end]) # Add each window to the windows list

    while len(windows) < min_windows: #  Loops until the the minimum window items has been found from the windows list
        base_window = windows[0] if windows else signal[:window_size] # Chooses a base signal window to augment, uses the first window if windows already exists otherwise use the first window_size time steps
        aug_types = ['noise', 'scale', 'shift', 'smooth'] # Define a list of the possible augmentation methods
        aug_type = np.random.choice(aug_types) # Randomly pick one augmentation type from the aug_types list
        augmented = augment_signal(base_window, aug_type) # Apply randomly selected augmentation from base window
        windows.append(augmented) # Append the augmented window to the windows list

    return windows # Returns the list of augmented windows list

def create_augmented_samples(signal, n_augmentations=5):
    """
    Purpose: creates multiple augmented versions of a given signal to improve the variety of training data
    Parameters:
        n_augmentations (int): # of augmented versions to create (default = 5)
    """
    augmented_samples = [signal]  # Includes original, unmodified signal in a new list

    aug_types = ['noise', 'scale', 'shift', 'smooth', 'channel_dropout'] # Creates a list that contains five types of augmentation techniques

    for i in range(n_augmentations): # Iterates through n_augmentations to create new augmented versions
        aug_type = aug_types[i % len(aug_types)] # Chooses one augmentation type from aug_types by indexing with i % len(aug_types)
        augmented = augment_signal(signal, aug_type) # Applies selected augmentation type to the input signal
        augmented_samples.append(augmented) # Adds the new augmented signal to the list of samples

    return augmented_samples # Returns the final list of all samples

def ensure_19_channels(signal):
    """
    Purpose: to ensure that a time-series signal has exactly 19 channels
    Parameters:
        signal (numpy.ndarray) : input EEG data where the row represents the time points and collumn represents the channels
    """

    current_channels = signal.shape[1] # Extracts the current number of channels (C)

    if current_channels == 19: # If signal already has 19 channels, nothing needs to be changed
        return signal # Returns the 19 channels
    elif current_channels < 19: # If the signal has fewer than 19 channels, there will be an interpolation of additional channels
        print(f"    Interpolating from {current_channels} to 19 channels") # Prints notice
        old_indices = np.linspace(0, 18, current_channels) # Positions the existing channels 0-18
        new_indices = np.arange(19) # Makes target positions for all 19 channels

        new_signal = np.zeros((signal.shape[0], 19)) # Initializes a new array for the interpolated signal

        for t in range(signal.shape[0]): # Iterate through each time step
            f = interp1d(old_indices, signal[t, :], kind='linear',bounds_error=False, fill_value='extrapolate') # Creates a linear interpolation function to estimate values at each of the 19 channels
            new_signal[t, :] = f(new_indices) # Applies the interpolation function at each of the 19 channels and stores the result as new channel values

        return new_signal # Returns the new signal with 19 channels
    else: # If the signal has more than 19 channels, it selects only the first 19 channels
        print(f"    Selecting first 19 channels from {current_channels}")
        return signal[:, :19]

# Improved Laplacian basis computation with 7 eigenmodes
def improved_compute_laplacian_basis(eeg_data, target_timesteps=256):
    """
    Purpose: Improve the Laplacian basis by computing the top 7 Laplacian eigenmodes
    Parameters:
        eeg_data (list): the raw EEG dataset
        target_timesteps (int): the target number of time steps for the output signals
    """
    print(f"\n🔍 Computing improved Laplacian eigenmode features (7 modes) for {len(eeg_data)} samples...")

    if not eeg_data:
        print("❌ No EEG data provided")
        return np.array([])

    n_channels = 19 # There should be 19 channels

    features = [] # Creates an empty list to store features for each each EEG samples

    all_signals = np.concatenate([sig for sig in eeg_data], axis=0) # Concatenate all EEG samples along the time axis
    global_mean = np.mean(all_signals, axis=0) # Calculates the average of all the time points for each of the 19 channels
    global_std = np.std(all_signals, axis=0) + 1e-8 # Compute the standard deviation per channel and adds a small constant to prevent division by 0

    print("🔧 Computing stable Laplacian basis...")
    sample_signals = eeg_data[::max(1, len(eeg_data)//50)]  # Every 50th signal creates a subsample the EEG dataset to reduce computation, creates a lightweight subset
    correlations = [] # Creates empty list to store colleration matrics for each sampled signal

    for sig in sample_signals: # Iterate through each EEG signal
        sig_norm = (sig - global_mean) / global_std # Use z-score normalization for each EEG signal across channels
        corr = np.corrcoef(sig_norm.T) # Compute the correlation matrix across EEG channels
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0) #Clean the correlation matrix by zeroing any NaN, inf, -inf values
        correlations.append(corr) # Append the correlation matruix to the correlations list for averaging

    avg_corr = np.mean(correlations, axis=0) # Compute the average correltion matrix across all the EEG data
    avg_corr += 1e-6 * np.eye(n_channels) # Add values to diagnal of matrix for numerical stability

    G = nx.Graph() # Create an empty graph G using NetworkX
    threshold = np.percentile(np.abs(avg_corr), 70)  # Computes the 70th percentile of absolute values of correlation coefficients

    for i in range(n_channels):
        for j in range(i+1, n_channels):
            if np.abs(avg_corr[i, j]) > threshold:
                G.add_edge(i, j, weight=np.abs(avg_corr[i, j]))

    # Compute stable Laplacian
    try:
        L = nx.normalized_laplacian_matrix(G, weight='weight').todense()
        L = np.nan_to_num(L, nan=0.0, posinf=0.0, neginf=0.0)
        eigenvals, stable_eigvecs = np.linalg.eigh(L)

        # Select eigenvectors corresponding to smallest non-zero eigenvalues (top 7)
        valid_idx = eigenvals > 1e-10
        if np.sum(valid_idx) >= 7:
            stable_eigvecs = stable_eigvecs[:, valid_idx][:, :7]
        else:
            stable_eigvecs = stable_eigvecs[:, :7]

    except Exception as e:
        print(f"⚠️ Stable Laplacian computation failed: {e}")
        stable_eigvecs = np.eye(n_channels)[:, :7]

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

    print(f"✅ Successfully computed {len(features)} feature samples with 7 eigenmodes")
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





#JAAHNAVI
# More robust neural clock simulation
def robust_neural_clock(signal, t_max=10.0, dt=0.01, tau=1.0, w_scale=10.0):
    """More robust neural clock simulation with better error handling"""
    '''
    Purpose: Simulate low-dimensional neural clock dynamics from EEG multichannel
    input. Extract dominant eigenmodes from graph Laplacan based on signal correlations
    and simulates temporal evolution of system using nonlinear dynamics.
    Parameters: signal (np.ndarray): Time series EEG signal of shape (time, channels)
                t_max (float): Maximum simulation time (seconds)
                dt (float): Time step for simulation
                tau (float): Time constant for dynamics -> affects decay rate
                w_scale (float): Scaling factor for coupling matrices in neural dynamics
    Returns: a (np.ndarray): Simulated neural activity in eigenmode space
                             shape: (7, timesteps)
    '''
    try:
        n_channels = signal.shape[1] # Get number of channels from input signal matrix

        # Compute correlation matrix between channels
        # -> Transpose signal so rows are channels
        corr = np.corrcoef(signal.T)
        # Replace NaNs or infinite values to ensure numerical stability
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

        # Ensure correlation matrix is positive semidefinite
        eigenvals, eigenvecs = np.linalg.eigh(corr) #Perform eigenmode decomposition
        # Clamp small/negative values to small positive value
        eigenvals = np.maximum(eigenvals, 1e-8)
        #Reconstruct correlation matrix to ensure validity for spectral analysis
        corr = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T

        # Create binary adjacency matrix by thresholding absolute correlations
        # at 60th percentile
        threshold = np.percentile(np.abs(corr), 60)
        adj_matrix = (np.abs(corr) > threshold).astype(float)

        # Compute degree matrix and normalized Laplacian
        # Compute degree vector (sum of weights per node)
        degree = np.sum(adj_matrix, axis=1)
        degree = np.maximum(degree, 1e-8)  # Avoid division by zero by clamping
        D_inv_sqrt = np.diag(1.0 / np.sqrt(degree))
        # Construct symmetric normalized Laplacian
        L = np.eye(n_channels) - D_inv_sqrt @ adj_matrix @ D_inv_sqrt

        # Extract eigenvectors (modes) from Laplacian for projection
        # into low-dimensional space
        eigenvals, eigenvecs = np.linalg.eigh(L)

        # Project to top 7 modes
        avg_signal = np.mean(signal, axis=0) #Compute spatial average of signal
        # Project onto first 7 eigenvectors (lowest frequency spatial modes)
        # to get initial mode amplitudes
        a0 = eigenvecs[:, :7].T @ avg_signal

        # Simulate dynamics
        n_modes = 7
        timesteps = int(t_max / dt)
        # Initialize array a to store simulated dynamics for each mode
        a = np.zeros((n_modes, timesteps))
        a[:, 0] = a0 # First timestep set to initial condition a0

        # Reduced coupling strength for stability
        # Define diagonal weight matrix W (weakened via 0.1)
        # for decoupled but scaled dynamics
        W = w_scale * np.eye(n_modes) * 0.1
        I = np.ones(n_modes) * 0.1 #Constant input I for each mode to sustain activity

        # Iterate through each timestep and simulate nonlinear dynamics using tanh activation
        for t in range(1, timesteps):
            f = np.tanh(W @ a[:, t-1] + I)
            # Leaky integrator to update states
            da = (-a[:, t-1] + f) / tau
            a[:, t] = a[:, t-1] + dt * da

            # Stability check
            # If any mode value becomes too large (suggests instability),
            # reset with exponential decay based on initial value
            if np.any(np.abs(a[:, t]) > 10):
                print(f"⚠️ Instability detected at t={t}, resetting...")
                a[:, t] = a0 * np.exp(-t * 0.001)  # Exponential decay fallback

        # Return simulated time series in eigenmode space
        return a

    except Exception as e:
        print(f"⚠️ Neural clock simulation failed: {e}")
        # Return stable dummy trajectory
        # Prepare time array and output placeholder for fallback
        timesteps = int(t_max / dt)
        t_array = np.linspace(0, t_max, timesteps)
        a = np.zeros((7, timesteps))

        # Create fallback oscillatory patterns in case simulation fails
        for i in range(7):
            freq = 0.1 * (i + 1)
            # Each mode is decaying sinusoid with increasing frequency
            a[i, :] = np.sin(2 * np.pi * freq * t_array) * np.exp(-t_array * 0.1)

        #Return fallback trajectory
        return a

def robust_extract_clock_features(mode_traj, fs=100):
    '''
    Purpose: extracts spectral and amplitude-based features from each mode
    of a simulated neural trajectory. Designed to handle noisy/degenerate
    inputs gracefully
    Parameters: mode_traj (np.ndarray): Array of simulated neural dynamics,
                                        shape: (n_modes, timepoints)
                fs (int): Sampling frequency in Hz, used to compute power spectrum
                          (default=100 Hz)
    Returns: features (List[float]): flattened list of clock features per mode
                                     format: [dom_freq_0, mean_amp_0, std_amp_0,
                                              dom_freq_0, mean_amp_1, std_amp_1, ...]
    '''
    features = [] # Holds extracted features for all modes

    # Iterate through each mode in trajectory, tracking index for error reporting
    for mode_idx, mode in enumerate(mode_traj):
        try:
            # Ensure mode is valid
            # Skip this mode if too short or all zeros
            if len(mode) < 10 or np.all(mode == 0):
                # Use default features if mode is invalid
                # Append default fallback features for invalid input:
                # low frequency, low amplitude, low variance
                features.extend([0.1, 0.1, 0.1])
                continue

            # Compute power spectral density (PSD) using periodogram method
            freqs, power = periodogram(mode, fs=fs)

            # Ensure we have valid frequency data
            # Check for degenerate PSD (ex. constant signal or no valid frequency content)
            if len(freqs) < 2 or np.all(power == 0):
                #Append fallback features and skip if power spectrum is invalid
                features.extend([0.1, 0.1, 0.1])
                continue

            # Dominant frequency
            dom_freq = freqs[np.argmax(power)] #Extract dominant frequency (highest power)
            # Clip dominant frequency to stay within Nyquist limit [0, fs/2]
            dom_freq = np.clip(dom_freq, 0, fs/2)

            # Amplitude features
            mean_amp = np.mean(np.abs(mode)) # Mean amplitude by averaging abs values
            # Calculate standard deviation of mode -> measure amplitude variability
            std_amp = np.std(mode)

            # Ensure features are finite
            dom_freq = dom_freq if np.isfinite(dom_freq) else 0.1 # Use 0.1 if NaN or Inf
            mean_amp = mean_amp if np.isfinite(mean_amp) else 0.1 # Use 0.1 if NaN or Inf
            std_amp = std_amp if np.isfinite(std_amp) else 0.1 # Use 0.1 if NaN or Inf

            # Add all 3 computed features for current mode to features list
            features.extend([dom_freq, mean_amp, std_amp])

        except Exception as e:
            print(f"⚠️ Feature extraction failed for mode {mode_idx}: {e}")
            # Use default features
            features.extend([0.1, 0.1, 0.1]) # Append fallback features if exception occurs

    return features # Return full list of extracted (or default) features for all modes

# Enhanced training function with confusion matrix plotting
def train_crossval_improved(X_ts, X_clock, y, num_folds=5, max_epochs=150, patience=25, batch_size=32):
    '''
    Purpose: Train deep learning model using k-fold cross-validation.
    Evaluates classification performance across folds, applies early stopping,
    uses dynamic loss weighting, plots fold-wise confusion matrices
    Parameters:
        X_ts (torch.Tensor): Input tensor of time-series EEG features
                             shape: [samples, channels, time]
        X_clock (torch.Tensor): Input tensor of neural clock features
                                shape: [samples, modes, time]
        y (torch.Tensor): Ground-truth class labels
                          shape: [samples]
        num_folds (int): # of k-folds for cross-validation
        max_epochs (int): Max # of epochs per fold
        patience (int): early stopping threshold (in epochs)
        batch_size (int): # of samples per training batch
    Returns:
        mean_score (float): Mean classification accuracy across all folds
        std_score (float): Standard deviation of accuracy across folds
    '''
    # Selects best available devce (MPS for Apple Silicon -> CUDA -> CPU)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

    # Use stratified splits to preserve class balance across training/validation splits
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
    # Lists to store per-fold metrics/predictions
    all_scores = []
    all_predictions = []
    all_true_labels = []

    confusion_stats = {'TP': [], 'FP': [], 'FN': [], 'TN': []}
    metrics_table = []
    # store a list to aggregrate different Receiver Operating Characteristic (ROC) curves
    # a ROC curve illustrates the performance of a binary classification model across all possible thresholds
    # - compares true positive rate vs. false positive rate
    # - represents how well the model distinguishes between positive and negative cases.
    # - ideally, we would want a curve closer to the op-left corner (lower false positive rate)
    roc_agg = []
    y_all, y_all_logits = [], []

    # 2x3 grid of subplots to visualize confusion matrices from each fold
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Confusion Matrices for Each Fold', fontsize=16)

    # Flatten axes array for easier indexing
    axes = axes.flatten()

    #Iterate over k-fold splits
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_ts, y)):
        print(f"\n🔁 Fold {fold+1}/{num_folds}")

        # Create training and validation datasets using index masks from split
        train_dataset = TensorDataset(X_ts[train_idx], X_clock[train_idx], y[train_idx])
        val_dataset = TensorDataset(X_ts[val_idx], X_clock[val_idx], y[val_idx])

        # Wrap datasets in PyTorch DataLoaders to enable batch training
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # Instantiate classification model and move to selected device
        model = ImprovedEEGNet(modes=7).to(device)

        # Layer-specific learning rates for diff components of model w/ AdamW optimizer
        optimizer = torch.optim.AdamW([
            {'params': model.classifier.parameters(), 'lr': 1e-3},
            {'params': model.gru.parameters(), 'lr': 5e-4},
            {'params': [p for n, p in model.named_parameters() if 'conv' in n], 'lr': 1e-4}
        ], weight_decay=1e-4)

        # Reduce learning rate when validation accuracy plateaus for 8 epochs
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=8)

        loss_fn_cls = nn.CrossEntropyLoss() # Classification loss
        loss_fn_rec = nn.MSELoss() # Reconstruction loss

        # Variables to track best performance and apply early stopping
        best_val_acc = 0.0
        epochs_no_improve = 0

        for epoch in range(max_epochs):
            # Initialize training metrics
            model.train()
            train_loss_epoch = 0
            train_correct = 0
            train_total = 0

            # Forward pass: model returns logits,
            # reconstruction output, target for reconstruction
            for batch_ts, batch_clock, batch_y in train_loader:
                batch_ts, batch_clock, batch_y = batch_ts.to(device), batch_clock.to(device), batch_y.to(device)

                logits, recon, cnn_target = model(batch_ts, batch_clock)

                # Compute classification and reconstruction losses
                loss_cls = loss_fn_cls(logits, batch_y)
                loss_rec = loss_fn_rec(recon, cnn_target)

                # Decaying weighting factor alpha
                # -> reduce reconstruction loss importance over time
                alpha = 0.05 * (1 - epoch / max_epochs)
                loss = loss_cls + alpha * loss_rec

                # Backpropagation with gradient clipping for stability
                # Clears gradient of model parameters from previous backward pass
                optimizer.zero_grad()
                loss.backward() # Computes gradients of loss wrt all parameters
                                # that have requires_grad=True
                # Clip gradients so that norm does not exceed 1.0
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                # Apply computed gradients to update model parameters using AdamW optimizer
                optimizer.step()

                # Update training stats
                # Add scalar value of total loss (classification + weighted reconstruction)
                # for batch to epoch's running total
                train_loss_epoch += loss.item()
                # Convert raw output logits to predicted class indices
                # by selecting argmax across class dimension (dim=1)
                preds = torch.argmax(logits, dim=1)
                # Compare predicted vs ground truth labels and add # of correct
                # predictions to train_correct
                train_correct += (preds == batch_y).sum().item()
                # Increment total # of training samples in epoch
                train_total += batch_y.size(0)

            # Training accuracy as ratio of correctly predicted samples
            train_acc = train_correct / train_total

            # Evaluate validation accuracy without gradient tracking
            model.eval() # Switch model to evaluation model
                         # -> disables dropout, batch norm updates, etc.
            # Reset validation counters
            val_correct = 0
            val_total = 0

            # Disables gradient computation for validation phase
            # -> reduce memory usage/speed up computation
            with torch.no_grad():
                # Iterate through validation data
                for batch_ts, batch_clock, batch_y in val_loader:
                    # Move data tensors to same device (CPU/GPU) as model
                    batch_ts, batch_clock, batch_y = batch_ts.to(device), batch_clock.to(device), batch_y.to(device)

                    # Forward pass through model
                    logits, _, _ = model(batch_ts, batch_clock)
                    preds = torch.argmax(logits, dim=1) # Predicted labels from logits
                    # Count # of correct predictions and total validation samples
                    val_correct += (preds == batch_y).sum().item()
                    val_total += batch_y.size(0)

            # Calculate validation accuracy for that epoch
            val_acc = val_correct / val_total

            # Inform learning rate scheduler of current validation accuracy
            # -> reduces learning rate if performance plateaus
            scheduler.step(val_acc)
            # Log epoch stats
            print(f"Epoch {epoch+1:3d} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

            # Stop training if validation accuracy doesn't improve for patience epochs
            # Update best accuracy if improved -> increment counter if no improvement
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            # Stop training if no improvement for patience epochs
            # -> prevents overfitting/wasting resources
            if epochs_no_improve >= patience:
                print(f"⏹️ Early stopping triggered at epoch {epoch+1}")
                break

        # Collect predictions
        model.eval() # Put model in evaluation mode
        fold_predictions = [] # Store predition labels for current fold
        fold_true_labels = [] # Store ground truth labels for current fold
        fold_prob_scores = []


        # Disable gradient tracking (not training here)
        with torch.no_grad():
            # Iterate over validation set for final evaluation after trainng fold
            for batch_ts, batch_clock, batch_y in val_loader:
                # Transfer validaton data to same device as model
                batch_ts, batch_clock, batch_y = batch_ts.to(device), batch_clock.to(device), batch_y.to(device)
                logits, _, _ = model(batch_ts, batch_clock) # Forward pass through model
                # Convert output logits to predicted class indices
                probs = torch.softmax(logits, dim=1) # calculates probability of the positive class for each sample in logits, convert to numpy array
                preds = torch.argmax(logits, dim=1)
                # Convert predictions and ground truths to NumPy arrays
                # -> append to tracking lists
                fold_predictions.extend(preds.cpu().numpy())
                fold_true_labels.extend(batch_y.cpu().numpy())
                fold_prob_scores.extend(probs[:, 1].cpu().numpy())

        # Compute and plot confusion matrix (2x2 for binary classification)
        # using true vs predicted labels
        acc = accuracy_score(fold_true_labels, fold_predictions) # Computes classification accuracy (# correct/ # total predictions)
        prec = precision_score(fold_true_labels, fold_predictions) # precision score = TP/(TP+FP)
        rec = recall_score(fold_true_labels, fold_predictions) # recall score = TP/(TP+FN)
        f1 = f1_score(fold_true_labels, fold_predictions) # f1 score = 2*(precision*recall)/(precision+recall)
        f2 = fbeta_score(fold_true_labels, fold_predictions, beta=2) # f2 score = f1 score but more emphasis on recall

        # Generate a confusion matrix
        cm = confusion_matrix(fold_true_labels, fold_predictions)
        tn, fp, fn, tp = cm.ravel() # flatten multi-dimensional array into a one-dimensional array for each metric
        # add each metric to confusion matrix bar graph
        confusion_stats['TP'].append(tp)
        confusion_stats['FP'].append(fp)
        confusion_stats['FN'].append(fn)
        confusion_stats['TN'].append(tn)
        # Store the ROC curve for each fold
        fpr, tpr, _ = roc_curve(fold_true_labels, fold_prob_scores)
        roc_agg.append((fpr, tpr))
        # Add the different metrics to the metric table
        metrics_table.append([f"Fold {fold+1}", acc, prec, rec, f1, f2])
        all_scores.append(acc)
        y_all.extend(fold_true_labels)
        y_all_logits.extend(probs)

    # Compile the table into a pandas dataframe and print the metric table
    df = pd.DataFrame(metrics_table, columns=["Fold", "Accuracy", "Precision", "Recall", "F1", "F2"])
    print("\n📋 Cross-Validation Metrics Table:")
    print(df)

    # Bar graphs for TP, FP, FN, TN
    # Single bar graph with averages and error bars for TP, FP, FN, TN
    keys = ['TP', 'FP', 'FN', 'TN']
    means = [np.mean(confusion_stats[key]) for key in keys] # calculate the means of each metric; will be the height of the bar
    mins = [np.min(confusion_stats[key]) for key in keys]   # calculate the min values of each metric
    maxs = [np.max(confusion_stats[key]) for key in keys]   # calculate the max values of each metric
    # Calcuate the variance in the mean
    # - the top of the error bar indicates the maximum value for the metric across all folds
    # - the bottom of the error indicates the minimum value for the metric across all folds
    errors = [[mean - min_, max_ - mean] for mean, min_, max_ in zip(means, mins, maxs)]
    # Display the errors as error bars on the graph
    errors = np.array(errors).T
    # Plot the bar graph using matplotlib
    plt.figure(figsize=(8, 6))
    bars = plt.bar(keys, means, yerr=errors, capsize=10, color=['skyblue', 'salmon', 'gold', 'limegreen'])
    plt.title("Average Confusion Matrix Metrics Across Folds")
    plt.ylabel("Count")
    plt.grid(axis='y')
    plt.show()

    # Plot the ROC Curve
    # The stored ROC curve from each of the 5 folds will be plotted in the color gray
    # Then we will calculate the average ROC curve and plot that in blue
    plt.figure(figsize=(8, 6))
    for fpr, tpr in roc_agg:
        plt.plot(fpr, tpr, color='gray', alpha=0.3)

    # Calculate mean ROC curve and mean area under curve (AUC) value
    mean_fpr = np.linspace(0, 1, 100)
    interp_tprs = [np.interp(mean_fpr, fpr, tpr) for fpr, tpr in roc_agg]
    mean_tpr = np.mean(interp_tprs, axis=0)
    mean_auc = auc(mean_fpr, mean_tpr)

    # Plot the resulting ROC graph
    plt.plot(mean_fpr, mean_tpr, label=f"Mean ROC (AUC = {mean_auc:.2f})", color='blue')
    plt.plot([0, 1], [0, 1], linestyle='--', color='black')
    # Title and label axes
    plt.title("Average ROC Curve Across Folds")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid()
    plt.show()

# Enhanced pipeline with more data extraction
def run_enhanced_pipeline(target_samples=2000, samples_per_file=10):
    '''
    Purpose: runs entire pipeline:
                Loads EEG data, preprocesses, projects into Laplacian space,
                simulates neural clocks, extracting features, reshapes data,
                trains model
    Parameters: None
    Returns: mean accuracy and the standard deviation of the accuracy
    '''
    print(f"🚀 Running enhanced pipeline targeting {target_samples} samples...")

    # 1. Load EEG datasets

    # Load each of the four folders from the dataset
    # Each folder contains many .mat files with EEG data
    # Each .mat file is roughly the shape 20,000 x 19 (20,000 timepoints by 19 channels)
    base_path = "Dataset10"
    folders = {
        'ADHD_part1': 1,
        'ADHD_part2': 1,
        'Control_part1': 0,
        'Control_part2': 0
    }

    # 2. Preprocess all groups

    # Aggregate all samples/labels into single lists
    # Also preprocess each group to extract multiple samples per file
    all_signals, all_labels = [], []
    for folder, label in folders.items():
        folder_path = os.path.join(base_path, folder)
        signals, labels = enhanced_preprocess_group(folder_path, label,
                                                  samples_per_file=samples_per_file)
        all_signals.extend(signals)
        all_labels.extend(labels)

    print(f"\n✅ All datasets loaded: {len(all_signals)} trials (all with 19 channels)")

    # 3. Laplacian Projection
    # Improved feature extraction with 7 modes
    lap_feats = improved_compute_laplacian_basis(all_signals, target_timesteps=256)

    # Ensure that Laplacian features were actually extracted (and that the above function did not abort)
    if lap_feats.size == 0:
        print("❌ No valid Laplacian features computed")
        return 0.0, 0.0

    # 4. Simulate clocks and extract features
    # Extract clock features with better error handling (7 modes = 21 features)
    clock_feats = []
    valid_indices = []

    # Ensure that robust_extract_clock_features was passed for each sample without an error
    for idx, sig in enumerate(lap_feats):
        try:
            clock_feat = robust_extract_clock_features(robust_neural_clock(sig))

            # Validate clock features (7 modes * 3 features = 21 features)
            if len(clock_feat) == 21 and np.all(np.isfinite(clock_feat)):
                clock_feats.append(clock_feat)
                valid_indices.append(idx)
            # if 15 features were not extracted (i.e., there was an error in calculating
            # one of the features)
            else:
                print(f"⚠️ Invalid clock features for sample {idx}: expected 21, got {len(clock_feat)}")

        except Exception as e:
            print(f"⚠️ Clock feature extraction failed for sample {idx}: {e}")
            continue

    if not clock_feats:
        print("❌ No valid clock features computed")
        return 0.0, 0.0

    # Keep only samples with valid clock features
    lap_feats = lap_feats[valid_indices]
    all_labels = [all_labels[i] for i in valid_indices]
    # Prepare data (7 modes, 256 timesteps)
    X_ts = np.stack([lap.T for lap in lap_feats])  # (N, modes=7, timesteps=256)
    X_clock = np.stack(clock_feats)  # (N, 21)
    y = np.array(all_labels)

    # Improved data cleaning from the previous dataset
    # Remove samples with NaNs or extreme values
    ts_valid = ~np.isnan(X_ts).any(axis=(1, 2)) & np.isfinite(X_ts).all(axis=(1, 2))
    clock_valid = ~np.isnan(X_clock).any(axis=1) & np.isfinite(X_clock).all(axis=1)

    # Remove outliers (samples with values > 5 std from mean)
    ts_outliers = np.abs(X_ts - np.mean(X_ts, axis=0)) > 5 * np.std(X_ts, axis=0)
    ts_valid = ts_valid & ~ts_outliers.any(axis=(1, 2))
    clock_outliers = np.abs(X_clock - np.mean(X_clock, axis=0)) > 5 * np.std(X_clock, axis=0)
    clock_valid = clock_valid & ~clock_outliers.any(axis=1)
    # aggregate Laplacian + clock features
    valid_mask = ts_valid & clock_valid
    X_ts = X_ts[valid_mask]
    X_clock = X_clock[valid_mask]
    y = y[valid_mask]
    # Normalize features using standard scaler
    scaler_clock = StandardScaler()
    X_clock = scaler_clock.fit_transform(X_clock)
    # 5. Prepare tensors for training
    # Convert to tensors to get to a format suitable for input into pytorch
    X_ts_tensor = torch.tensor(X_ts, dtype=torch.float32)
    X_clock_tensor = torch.tensor(X_clock, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)


    print(f"\nFinal data shapes:")
    print(f"X_ts: {X_ts_tensor.shape} (modes=5, timesteps=256)")
    print(f"X_clock: {X_clock_tensor.shape} (15 features from 5 modes)")
    print(f"y: {y_tensor.shape}")
    print(f"Class distribution: {np.bincount(y)}")

    # Train model
    # train_crossval_improved(X_ts_tensor, X_clock_tensor, y_tensor,
                                               # num_folds=5, max_epochs=200, patience=30, batch_size=16)

    combined_feats = [np.concatenate([lap.flatten(), clock]) for lap, clock in zip(lap_feats, clock_feats)]

    X_train, X_test, y_train, y_test = train_test_split(combined_feats, all_labels, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100,random_state=42)    # define the baseline RFC with 100 estimators
    model.fit(X_train, y_train)     # fit the model on the data
    preds = model.predict(X_test)   # predict on new data
    # Calculate metrics: accuracy, precision, recall, f1, f22
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    f2 = fbeta_score(y_test, preds, beta=2)

    print(f"\n🎯 Final ADHD Prediction Accuracy: {acc:.4f}")
    print(f"\n🎯 Final ADHD Prediction Precision: {prec:.4f}")
    print(f"\n🎯 Final ADHD Prediction Recall: {rec:.4f}")
    print(f"\n🎯 Final ADHD Prediction F1: {f1:.4f}")
    print(f"\n🎯 Final ADHD Prediction F2: {f2:.4f}")
    print("\n")

# Run the improved pipeline
if __name__ == "__main__":
    run_enhanced_pipeline()