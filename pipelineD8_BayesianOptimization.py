# Importing libraries
import torch.nn as nn
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, train_test_split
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
import optuna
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

# 6. EEGNet
class EEGNet(nn.Module):
    def __init__(
        self,
        cnn_channels=32,      # EEG output channels after passing through CNN model
        kernel_size=7,        # Number of time steps each filter spans
        gru_hidden=64,        # Dimension of the GRU's hidden state
        mlp_hidden=128,       # Size of the hidden layer outputted from the MLP classifier
        modes=2,              # Number of inputted EEG modes
        timesteps=100         # Number of time steps per EEG sequence
    ):
        """
        Produces a deep neural network combining the EEG_1DCNN, EEG_GRU, Koopman Linear, EEGDecoder, and MLP Classifier classes
        """
        super(EEGNet, self).__init__() # Initializes the parent class
        self.cnn = EEG_1DCNN(
            in_channels=modes, # Number of EEG modes for per time step
            out_channels=cnn_channels, # Ensures the convolutional filters to learn are equal in the input and output maps
            kernel_size=kernel_size # Controls the timesteps for each filter
        )

        self.gru = EEG_GRU( # Assigns the GRU
            input_size=cnn_channels, # Takes in the number of CNN outputchannels produced by each time-step
            hidden_size=gru_hidden # Takes number of neurons from hidden state vector to process temporal patterns through GRU
        )

        self.koopman = KoopmanLinear( # Uses Koopman Operator to linearize the data and reduce noise
            hidden_size=gru_hidden # Passes the value of the hidden_size from the GRU layer to the Koopman layer
        )

        self.decoder = EEGDecoder( # Restores the CNN data from the Koopman-transformed space
            hidden_size=gru_hidden, # Passes the value of the hidden size from the Koopman layer to map it back to original state
            original_feature_size=cnn_channels # Ensures the reconstructed state matches the dimensionality of the original CNN output
        )
        # === Stage 5: MLP Classifier ===
        # Takes final latent state (last time step) and maps to logits.
        self.mlp = MLPClassifier( # Takes the final latent representation and passes it to the MLP Classifier
            input_size=gru_hidden, # Passes the value of the hidden size from the reconstructed CNN data
            hidden_size=mlp_hidden # Uses hidden layer of the neural network to add non-linearity before making predictions
        )

    def forward(self, x):
        """
        Purpose: forward passes the EEG data through the full EEGNet pipeline
        x: raw EEG data input
        """
        cnn_out = self.cnn(x) # Applies the 1D CNN model to examine local patterns
        # Prepare GRU input from CNN output where (0,2,1) refers to the (batch_size, timesteps, cnn_channels)
        cnn_target = cnn_out.permute(0, 2, 1)
        rnn_out = self.gru(cnn_target) # Passes the altered CNN output to the GRU
        koopman_out = self.koopman(rnn_out) # Performs the Koopman transformation over the GRU latent spce
        reconstructed = self.decoder(koopman_out) # Decodes the Koopman-transformed space to minimize any loss
        final_state = koopman_out[:, -1, :] # Selects the final state of all samples with their features at the last time step
         # Passes the final state after the EEG data has been passed through the sequence to make prediction
        logits = self.mlp(final_state)
        """
        Output:

        logits - raw class scores for ADHD classification from the MLP
        reconstructed - reconstructed CNN outputs after applying the Koopman transform
        cnn_target - the value used to compare model's predictions to measure accruacy

        """
        return logits, reconstructed, cnn_target

# ---------------------------------------------------
# train_crossval: K-Fold Cross-Validation Training Loop
#
# Performs model training and evaluation using k-fold splits.
# Also uses Bayesian Optimization to select the best neural network parameters.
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
def train_crossval(X, y, num_folds=5, n_trials=50, epochs=500):
    device = torch.device("mps") # Sets MPS as the computation device
    kf = KFold(n_splits=num_folds, shuffle=True, random_state=42) # Shuffles the data before splitting into folds; same splits each run
    all_scores = [] # List to store the performance scores

    # Stores a dictionary containing key metrics about the model's performance
    # TP = true positive, FP = false positive, FN = false negative, TN = true negative
    confusion_stats = {'TP': [], 'FP': [], 'FN': [], 'TN': []}
    metrics_table = []
    # store a list to aggregrate different Receiver Operating Characteristic (ROC) curves
    # a ROC curve illustrates the performance of a binary classification model across all possible thresholds
    # - compares true positive rate vs. false positive rate
    # - represents how well the model distinguishes between positive and negative cases.
    # - ideally, we would want a curve closer to the op-left corner (lower false positive rate)
    roc_agg = []
    y_all, y_all_logits = [], []

    # Iterates through each fold  where train_idx and val_idx are the training and validation sample arrays
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        print(f"\n📊 Starting Fold {fold+1}/{num_folds} with Bayesian Optimization")

        x_train = X[train_idx].to(device) # Moves training samples from X to MPS
        y_train = y[train_idx].to(device) # Moves corresponding targets for X to MPS
        x_val = X[val_idx].to(device) # Selects validation data
        y_val = y[val_idx].to(device) # Selects the valdation data labels

        '''
        Purpose: perform Bayesian Optimization to determine the set of EEGNet model parameters
        that would maximize the accuracy.
        Parameters: trial (Any): represents a single execution of the objective function
        Returns: the accuracy of the model with the suggested hyperparameters from the Bayesian algorithm
        '''
        def objective(trial):
            # We are going to optimize five hyperparameters within the EEGNet class: cnn_channels, kernel_size, gru_hidden, mlp_hidden, and lr (learning rate)
            # The next five lines suggest minimum and maximum values for each of these hyperparameters
            cnn_channels = trial.suggest_int("cnn_channels", 16, 128)
            kernel_size = trial.suggest_int("kernel_size", 3, 11, step=2)
            gru_hidden = trial.suggest_int("gru_hidden", 32, 256)
            mlp_hidden = trial.suggest_int("mlp_hidden", 32, 256)
            lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)

            # Create a model with these suggested hyperparameters
            # Note that we are not optimizing # modes or # timesteps
            model = EEGNet(
                cnn_channels=cnn_channels,
                kernel_size=kernel_size,
                gru_hidden=gru_hidden,
                mlp_hidden=mlp_hidden,
                modes=X.shape[1],
                timesteps=X.shape[2]
            ).to(device)

            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4) # Uses Adam optimzer to update model weights
            loss_fn_cls = nn.CrossEntropyLoss() # Applies binary cross-entropy loss function to compare logits and the y targets
            loss_fn_rec = nn.MSELoss() # Applies mean squared error loss for reconstruction

            # Perform Bayesian Optimziation for just 100 epochs (to reduce training time for optimal hyperparameter selection)
            # Note that this is NOT the actual training stage yet! This is just the process of choosing best hyperparameters
            for epoch in range(100):
                model.train() # Switches to training mode
                logits, recon, cnn_target = model(x_train) # Collects raw and rescontruction ouput as well as its target for training
                loss_cls = loss_fn_cls(logits, y_train) # Computes classification loss
                loss_rec = loss_fn_rec(recon, cnn_target) # Computes reconstruction loss
                loss = loss_cls + 0.1 * loss_rec # Optimization : classifcation is weighted more than the reconstruction
                optimizer.zero_grad() # Clears gradient for cleaning
                loss.backward() # Computes the gradients of loss in respect to the parameters
                optimizer.step() # Updates the model parameters

            model.eval() # Switches to evaluation mode
            with torch.no_grad(): # Disables PyTorch's gradient calculation to reduce computation time
                logits, _, _ = model(x_val) # Sets the raw prediction scores as outputs from the model
                preds = torch.argmax(logits, dim=1).cpu().numpy() # Coverts logits to the predicted class labels along the class dimension
                true = y_val.cpu().numpy() # Moves y_val (true labels) to the CPU
                acc = accuracy_score(true, preds) # Computes classification accuracy (# correct/ # total predictions)
            return acc
        # We want to maximize the objective function (i.e., we want to maximize the accuracy)
        # The trial with the best accuracy gives us the model with the best hyperparameters
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials)

        # Save best parameters
        best_params = study.best_params
        print(f"✅ Best hyperparameters for Fold {fold+1}: {best_params}")

        # Retrain with best params for evaluation
        model = EEGNet(
            cnn_channels=best_params["cnn_channels"],
            kernel_size=best_params["kernel_size"],
            gru_hidden=best_params["gru_hidden"],
            mlp_hidden=best_params["mlp_hidden"],
            modes=X.shape[1],
            timesteps=X.shape[2]
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=best_params["lr"]) # Uses Adam optimizer to update model weights
        loss_fn_cls = nn.CrossEntropyLoss() # Applies binary cross-entropy loss function to compare logits and the y targets
        loss_fn_rec = nn.MSELoss() # Applies mean squared error loss for reconstruction


        for epoch in range(500): # Trains the model for 500 epochs
            model.train() # Switches to training mode
            logits, recon, cnn_target = model(x_train) # Collects raw and rescontruction ouput as well as its target for training
            loss_cls = loss_fn_cls(logits, y_train) # Computes classification loss
            loss_rec = loss_fn_rec(recon, cnn_target) # Computes reconstruction loss
            loss = loss_cls + 0.1 * loss_rec # Optimization : classifcation is weighted more than the reconstruction
            optimizer.zero_grad() # Clears gradient for cleaning
            loss.backward() # Computes the gradients of loss in respect to the parameters
            optimizer.step() # Updates the model parameters
            #Prints all  of the losses for each epoch
            print(f"Epoch {epoch}: Loss = {loss.item():.4f}, CLS = {loss_cls.item():.4f}, REC = {loss_rec.item():.4f}")

        model.eval() # Switches to evaluation mode
        with torch.no_grad(): # Disables PyTorch's gradient calculation to reduce computation time
            logits, _, _ = model(x_val) # Sets the raw prediction scores as outputs from the model
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy() # calculates probability of the positive class for each sample in logits, convert to numpy array
            preds = torch.argmax(logits, dim=1).cpu().numpy() # Coverts logits to the predicted class labels along the class dimension
            true = y_val.cpu().numpy() # Moves y_val (true labels) to the CPU
        
        acc = accuracy_score(true, preds) # Computes classification accuracy (# correct/ # total predictions)
        prec = precision_score(true, preds) # precision score = TP/(TP+FP)
        rec = recall_score(true, preds) # recall score = TP/(TP+FN)
        f1 = f1_score(true, preds) # f1 score = 2*(precision*recall)/(precision+recall)
        f2 = fbeta_score(true, preds, beta=2) # f2 score = f1 score but more emphasis on recall

        # Generate a confusion matrix
        cm = confusion_matrix(true, preds)
        tn, fp, fn, tp = cm.ravel() # flatten multi-dimensional array into a one-dimensional array for each metric
        # add each metric to confusion matrix bar graph
        confusion_stats['TP'].append(tp)
        confusion_stats['FP'].append(fp)
        confusion_stats['FN'].append(fn)
        confusion_stats['TN'].append(tn)
        # Store the ROC curve for each fold
        fpr, tpr, _ = roc_curve(true, probs)
        roc_agg.append((fpr, tpr))
        # Add the different metrics to the metric table
        metrics_table.append([f"Fold {fold+1}", acc, prec, rec, f1, f2])
        all_scores.append(acc)
        y_all.extend(true)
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

    print(f"\n🏁 Average Accuracy across {num_folds} folds: {np.mean(all_scores):.4f}")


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
    train_crossval(X_tensor, y_tensor)

    # Test a baseline random forest classifier (RFC) for comparison

    # Split the data using train_test_split: 80% for training, 20% for testing
    # This mirrors the approach we used to train the CNN+GRU+Koopman model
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

# Run the full pipeline
if __name__ == "__main__":
    run_pipeline()