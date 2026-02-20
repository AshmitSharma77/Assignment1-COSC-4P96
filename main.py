# all the imports i need for the project
import torch, torchvision, random, math, time, os
import torchvision.transforms as transforms
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats  # just for the t-test stuff
from torch.utils.data import DataLoader, random_split, ConcatDataset
from collections import Counter

def set_seed(seed):
    # this just sets a seed so the results are reproducible
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def apply_augmentation(images):
    # this is to apply 2 random transformations to the images 
    batch_size = images.size(0)
    augmented = images.clone()

    for i in range(batch_size):
        # Random horizontal flip with 50% probabilitythis is the first augmentation
        if random.random() > 0.5:
            augmented[i] = torch.flip(augmented[i], dims=[2])

        # Add random Gaussian noise for additional variationthis is the second augmentation
        # sigma=0.05 is small enough to not destroy the image but still adds meaningful variation
        noise = torch.randn_like(augmented[i]) * 0.05
        augmented[i] = torch.clamp(augmented[i] + noise, -1, 1)  # clamp to keep values in valid range

    return augmented

# we have to implement and compare 2 different preprocessing methods so i chose zscore and minmax
transform_zscore = transforms.Compose([
    transforms.RandomHorizontalFlip(),   # Augmentation 1: random flip
    transforms.RandomCrop(28, padding=4), # Augmentation 2: random crop
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)) # Z-score: (x0.5) / 0.5
])
# test transform for z-scoreno augmentation here because we dont want to mess with the test data
transform_zscore_test = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

# Min-max scaling to [0, 1]just uses ToTensor() which already scales pixels from 0-255 to 0-1
transform_minmax = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomCrop(28, padding=4), transforms.ToTensor()])
# test transform without augmentation
transform_minmax_test = transforms.Compose([transforms.ToTensor()])

def prepare_data(use_zscore=True, labeled_fraction=0.2, seed=42):
    # this function just loads/downloads(if its not there) the data and combines it into one and then splits it into train, val, and test sets
    set_seed(seed)

    # Select preprocessing method based on what we want to compare
    if use_zscore:
        train_transform = transform_zscore
        test_transform = transform_zscore_test
    else:
        train_transform = transform_minmax
        test_transform = transform_minmax_test

    # Load Fashion-MNIST dataset if the data is not there then it will just downlaod it
    train_data = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=train_transform)
    test_data = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=test_transform)

    # join train and test to create custom splits
    full_data = ConcatDataset([train_data, test_data])
    total = len(full_data)  # 70000 samples

    # calculate split sizes: 80% train, 10% val, 10% test
    train_size = int(0.8 * total)  
    val_size = int(0.1 * total)    
    test_size = total - train_size - val_size  
    
    # split the data into train, val, and test using random_split
    train_pool, val_set, test_set = random_split(full_data, [train_size, val_size, test_size])

    # split training pool into labeled and unlabeled
    labeled_size = int(labeled_fraction * len(train_pool))
    unlabeled_size = len(train_pool) - labeled_size
    labeled_set, unlabeled_set = random_split(train_pool, [labeled_size, unlabeled_size])

    return labeled_set, unlabeled_set, val_set, test_set

def print_stats():
    # just prints out some useful stats about the dataset so i can see whats going on
    # also saves it to a file so i can reference it later for the report
    labeled, unlabeled, val_set, test_set = prepare_data(use_zscore=True, labeled_fraction=0.2, seed=42)

    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    print(f"Dataset: Fashion-MNIST (70,000 samples, 10 classes)")
    print(f"Labeled training:   {len(labeled):,}")
    print(f"Unlabeled training: {len(unlabeled):,}")
    print(f"Validation:         {len(val_set):,}")
    print(f"Test:               {len(test_set):,}")

    labels = [label for _, label in labeled]
    print(f"\nClass distribution in labeled set ({len(labeled):,} samples):")
    for cls, count in sorted(Counter(labels).items()):
        print(f"Class {cls} ({class_names[cls]}): {count}")

    # Save statistics to file for report
    with open('stage1_stats.txt', 'w') as f:
        f.write("STAGE 1: DATASET STATISTICS\n")
        f.write("="*40 + "\n")
        f.write(f"Dataset: Fashion-MNIST\n")
        f.write(f"Total samples: 70,000\n")
        f.write(f"Labeled:    {len(labeled):,}\n")
        f.write(f"Unlabeled:  {len(unlabeled):,}\n")
        f.write(f"Validation: {len(val_set):,}\n")
        f.write(f"Test:       {len(test_set):,}\n\n")
        f.write("Class distribution (labeled set):\n")
        for cls, count in sorted(Counter(labels).items()):
            f.write(f"Class {cls} ({class_names[cls]}): {count}\n")

    print("\nStatistics saved to stage1_stats.txt")

def init_he(m):
    # he initsupposed to be the best for relu networks
    if isinstance(m, nn.Linear):
        nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
        nn.init.zeros_(m.bias)  # biases always start at 0

def init_normal(m):
    # normal init with small std, not the best but i wanted to compare
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0.0, std=0.01)
        nn.init.zeros_(m.bias)

def init_uniform(m):
    # Random uniform initialization
    # scales with fan-in: [-1/sqrt(fan_in), 1/sqrt(fan_in)]
    if isinstance(m, nn.Linear):
        fan_in = m.weight.size(1)
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(m.weight, -bound, bound)
        nn.init.zeros_(m.bias)


def build_model(dropout=0.0):
    """
    - Input: 28x28 = 784 pixels (flattened)
    - Hidden layer 1: 256 units with ReLU activation
    - Dropout (optional, for regularization)
    - Hidden layer 2: 128 units with ReLU activation
    - Output: 10 units (one per class no activationhandled by CrossEntropyLoss)
    """
    # i chose ReLU over sigmoid/tanh because it doesnt have the vanishing gradient problem
    # the dropout layers are optionalthey only do something when dropout > 0
    return nn.Sequential(
        nn.Flatten(), # Flatten 28x28 image
        nn.Linear(28*28, 256), # First hidden layer
        nn.ReLU(), # ReLU activation 
        nn.Dropout(dropout), # Dropout for regularization
        nn.Linear(256, 128), # Second hidden layer
        nn.ReLU(), # ReLU activation
        nn.Dropout(dropout), # Dropout for regularization
        nn.Linear(128, 10) # Output layer (10 classes)
    )


def train_model(seed=1, use_zscore=True, lr=0.01, momentum=0.9, dropout=0.0, weight_decay=0.0, semi_supervised=False, ssl_method='consistency', pseudo_threshold=0.95, labeled_fraction=0.2, epochs=5, init_method='he', return_curves=False):
    """
        seed: Random seed to get the same results
        use_zscore: z-score normalization or min-max
        lr: Learning rate for SGD optimizer
        momentum: Momentum term for SGD
        dropout: Dropout probability for regularization
        weight_decay: L2 regularization strength (lambda)
        semi_supervised: Enable consistency regularization on unlabeled data
        labeled_fraction: Fraction of training pool used as labeled data
        epochs: Maximum number of training epochs
        init_method: Weight initialization ('he', 'normal', or 'uniform')
        return_curves: If True, also return training/validation loss curves
    """
    # set the seed first so everything is reproducible
    set_seed(seed)

    # Load and split data into labeled, unlabeled, validation, and test sets
    labeled, unlabeled, val_set, test_set = prepare_data(use_zscore, labeled_fraction, seed)

    # Create data loaders for batching batch size of 64 is pretty standard
    train_loader = DataLoader(labeled, batch_size=64, shuffle=True)
    # Only create unlabeled_loader if there are unlabeled samples (avoid error when labeled_fraction=1.0)
    # this check is needed because when we do fully supervised (100% labels) theres no unlabeled data
    unlabeled_loader = DataLoader(unlabeled, batch_size=64, shuffle=True) if len(unlabeled) > 0 else None
    val_loader = DataLoader(val_set, batch_size=64)
    test_loader = DataLoader(test_set, batch_size=64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(dropout).to(device)

    # Apply selected weight initialization
    if init_method == 'he':
        model.apply(init_he)
    elif init_method == 'normal':
        model.apply(init_normal)
    elif init_method == 'uniform':
        model.apply(init_uniform)

    # Loss function CrossEntropyLoss combines softmax + negative log likelihood in one step
    criterion = nn.CrossEntropyLoss()

    # SGD optimizer with momentum weight_decay implements L2 regularization
    # the update rule is: v_t = alpha * v_{t-1} + grad, then w = w - lr * v_t
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)

    # Track losses for plotting and early stopping
    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    earlyStopCounter = 0  # Counter for early stopping counts how many times in a row val loss is bad

    # start timing the training
    start_time = time.time()

    for epoch in range(epochs):
        model.train()  # set to training mode (enables dropout)
        epoch_loss = 0.0

        # Gradually increase consistency loss weight from 0 to 1 over training
        # this is the warm-up schedule lets the model learn from labels first before adding consistency
        lambda_u = (epoch / epochs) if semi_supervised else 0.0

        # Iterator for unlabeled data (used in semi-supervised learning)
        # we need a separate iterator because we want to go through unlabeled data alongside labeled data
        unlabeled_iter = iter(unlabeled_loader) if (semi_supervised and unlabeled_loader is not None) else None

        # Iterate over labeled data
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device) # idk what this does tbh the documentation told me to do it

            # Zero gradients from previous iteration otherwise they accumulate
            optimizer.zero_grad()

            # Forward pass: compute predictions by passing images through the network
            outputs = model(images)

            # Compute supervised loss (cross-entropy between predictions and true labels)
            loss = criterion(outputs, labels)

            # Consistency regularization on unlabeled data
            if semi_supervised and lambda_u > 0 and unlabeled_iter is not None:
                # grab the next batch of unlabeled images
                try:
                    u_images, ignored_labels = next(unlabeled_iter)
                except StopIteration:
                    # if we run out of unlabeled data just restart from the beginning
                    unlabeled_iter = iter(unlabeled_loader)
                    u_images, ignored_labels = next(unlabeled_iter)

                u_images = u_images.to(device)

                if ssl_method == 'consistency':
                    # Get prediction on original unlabeled image (target) using no_grad() to avoid computing gradients for target
                    with torch.no_grad():
                        preds_target = torch.softmax(model(u_images), dim=1)

                    # Apply augmentation to create a different view
                    u_images_aug = apply_augmentation(u_images)
                    
                    # Get prediction on augmented image
                    preds_aug = torch.softmax(model(u_images_aug), dim=1)

                    # Consistency lossMSE between the two predictions
                    # if the model is good, these should be very similar
                    consistency_loss = torch.mean((preds_target - preds_aug) ** 2)

                    # Combine supervised and consistency losses
                    loss = loss + lambda_u * consistency_loss
                
                elif ssl_method == 'pseudo':
                    # pseudo-labeling: basically the model teaches itself using its own confident predictions
                    with torch.no_grad():
                        model.eval()  # switch to eval mode to get clean predictions
                        u_outputs = model(u_images)
                        probs = torch.softmax(u_outputs, dim=1)
                        max_probs, pseudo_labels = torch.max(probs, dim=1)  # get the most confident prediction
                        model.train()  # switch back to training mode

                    # Only use pseudo-labels where confidence exceeds the threshold (default 0.95)
                    # this way we only train on predictions the model is really sure about
                    mask = max_probs >= pseudo_threshold
                    if mask.any():
                        # filter to only keep the high-confidence samples
                        selected_u_images = u_images[mask]
                        selected_pseudo_labels = pseudo_labels[mask]
                        
                        # Forward pass on selected unlabeled images and compute cross-entropy with pseudo labels
                        u_outputs_train = model(selected_u_images)
                        loss_pseudo = criterion(u_outputs_train, selected_pseudo_labels)
                        
                        # Add pseudo-label loss
                        loss = loss + lambda_u * loss_pseudo

            # Backward pass: compute gradients
            loss.backward()
            
            # Update weights using gradients
            optimizer.step()

            # Track training loss
            epoch_loss += loss.item()

        # Average training loss for this epoch
        train_losses.append(epoch_loss / len(train_loader))

        model.eval()  # Set model to evaluation mode
        val_loss = 0
        
        # Disable gradient computation for validation
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_loss += criterion(outputs, labels).item()
        
        # Average validation loss
        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        # Early stopping criterion: E_V > mean(recent) + std(recent)
        # Use a window of the last 10 validation losses
        if len(val_losses) >= 5:
            recent = val_losses[-10:]  # look at last 10 losses
            mean_v = np.mean(recent)
            std_v  = np.std(recent)
            # check if current val loss is worse than mean + std
            if val_loss > mean_v + std_v:
                earlyStopCounter += 1
                # if it happens 10 times in a row then we stop
                if earlyStopCounter >= 10:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
            else:
                earlyStopCounter = 0  # reset if val loss improves

        # keep track of the best validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss

        print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_losses[-1]:.4f}")

    # Record total training time
    training_time = time.time() - start_time

    # Final test evaluation
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(1) == labels).sum().item()
            total   += labels.size(0)

    # calculate overall test accuracy as a percentage
    test_acc = 100.0 * correct / total

    # per-class accuracy want to see which clothing types its good/bad at
    class_correct = list(0. for i in range(10))
    class_total = list(0. for i in range(10))
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)  # get predicted class
            c = (predicted == labels).squeeze()  # boolean tensor of correct predictions
            for i in range(labels.size(0)):
                label = labels[i]
                class_correct[label] += c[i].item()
                class_total[label] += 1
    
    # convert to percentages
    class_accuracies = [100 * class_correct[i] / class_total[i] for i in range(10)]

    return test_acc, training_time, train_losses, val_losses, class_accuracies


def run_experiment(name, seeds, **kwargs):
    # runs the same experiment 3 times with different seeds and averages the results this way the results are more reliable and not just a lucky/unlucky run
    results, times, all_class_accs = [], [], []
    for seed in seeds:
        acc, time_taken, train_hist, val_hist, class_accs = train_model(seed=seed, **kwargs)
        results.append(acc)
        times.append(time_taken)
        all_class_accs.append(class_accs)
    
    # return everything as a dict so its easy to work with
    return {
        'Configuration': name,
        'Mean Acc': np.mean(results), # average accuracy across all seeds
        'Std Acc': np.std(results), # standard deviation to show how stable it is
        'Raw': results, # raw results for statistical tests later
        'Mean Time': np.mean(times), # average training time
        'Class Accs': np.mean(all_class_accs, axis=0).tolist() # per-class accuracy averaged across seeds
    }

if __name__ == "__main__":
    print("\n" + "="*60)
    print("="*60)

    # how many epochs to train for, change this if you want more/less training
    epoches = 5

    seeds = [1, 123, 12345]
    os.makedirs('results', exist_ok=True)  # create results folder if it doesnt exist

    # keeping track of how long each stage takes so i can report it
    stage_times = {}

    # STAGE 1: Dataset Statistics and Preprocessing Comparison
    # this stage loads the data, prints stats, and compares
    # z-score vs min-max preprocessing
    print("\n" + "-"*60)
    print("[STAGE 1] Dataset Statistics and Preprocessing Comparison")
    print("-"*60)

    t0 = time.time()
    print_stats()

    # Compare the two preprocessing methods on the same model/hyperparams
    print("\nPreprocessing comparison (zscore vs min-max):")
    prep_results = []
    for name, use_z in [("Z-Score Normalization", True), ("Min-Max Scaling [0,1]", False)]:
        print(f"{name}...")
        r = run_experiment(name, seeds, use_zscore=use_z, labeled_fraction=0.2, epochs=epoches)
        prep_results.append(r)
        print(f"-> {r['Mean Acc']:.2f}% ± {r['Std Acc']:.2f}%")

    # save results to csv so i can reference them in the report
    df_prep = pd.DataFrame([{'Preprocessing': r['Configuration'], 'Mean Accuracy': r['Mean Acc'], 'Std Accuracy': r['Std Acc']} for r in prep_results])
    df_prep.to_csv('results/stage1_preprocessing.csv', index=False)
    
    print("Stage 1 preprocessing results saved to results/stage1_preprocessing.csv")

    # Bar chart: preprocessing comparison
    # simple bar chart with error bars showing mean ± std
    fig, ax = plt.subplots(figsize=(7, 5))
    names  = [r['Configuration'] for r in prep_results]
    means  = [r['Mean Acc']      for r in prep_results]
    stds   = [r['Std Acc']       for r in prep_results]
    bars   = ax.bar(names, means, yerr=stds, capsize=6, color=['steelblue', 'coral'], alpha=0.85, edgecolor='black')
    
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Preprocessing Method Comparison', fontsize=14)
    ax.set_ylim(min(means) - 5, max(means) + 5)
    
    # add text labels on top of each bar showing the exact accuracy
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 0.3, f'{m:.2f}%', ha='center', va='bottom', fontsize=10)
    
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/stage1_preprocessing_comparison.png', dpi=300)
    plt.close()

    print("Preprocessing comparison plot saved.")

    # record how long stage 1 took
    stage_times['Stage 1'] = time.time() - t0

    # STAGE 2: Hyperparameter Tuning
    # trying different learning rates, momentum values, and
    # weight initialization methods to find the best combo
    print("\n" + "-"*60)
    print("[STAGE 2] Hyperparameter Tuning")
    print("-"*60)

    # this stage is where i try different learning rates, momentum values, and init methods
    t0 = time.time()

    # keeping momentum at 0.9 and only changing the learning rate
    # trying values from 0.001 (slow) to 0.1 (fast/unstable)
    print("\nLearning rate sweep (momentum=0.9):")
    lr_results = []
    for lr in [0.001, 0.01, 0.05, 0.1]:
        print(f"lr={lr}...")
        r = run_experiment(f"lr={lr}", seeds, lr=lr, epochs=epoches)
        lr_results.append(r)
        print(f"-> {r['Mean Acc']:.2f}% ± {r['Std Acc']:.2f}%")

    # keeping lr at 0.01 (best from above) and trying different momentum values
    # momentum helps accelerate training by accumulating gradient direction over time
    print("\nMomentum sweep (lr=0.01):")
    mom_results = []
    for mom in [0.5, 0.7, 0.9, 0.99]:
        print(f"momentum={mom}...")
        r = run_experiment(f"mom={mom}", seeds, momentum=mom, epochs=epoches)
        mom_results.append(r)
        print(f"-> {r['Mean Acc']:.2f}% ± {r['Std Acc']:.2f}%")

    # comparing he, normal, and uniform initialization with best lr and momentum
    print("\nWeight initialization comparison (lr=0.01, momentum=0.9):")
    init_results = []
    for init_name in ['he', 'normal', 'uniform']:
        print(f"init={init_name}...")
        r = run_experiment(f"init={init_name}", seeds, init_method=init_name, epochs=epoches)
        init_results.append(r)
        print(f"-> {r['Mean Acc']:.2f}% ± {r['Std Acc']:.2f}%")

    # Save all Stage 2 results to one CSV
    df2 = pd.DataFrame(lr_results + mom_results + init_results)
    df2.to_csv('results/stage2_hyperparams.csv', index=False)
    print("\nStage 2 results saved to results/stage2_hyperparams.csv")

    # plot the training and validation loss over epochs for the best hyperparameters
    print("\nGenerating training curves for best configuration (lr=0.01, mom=0.9, He init)...")
    _, _, train_curve, val_curve, _ = train_model(seed=1, lr=0.01, momentum=0.9, epochs=epoches, return_curves=True)

    plt.figure(figsize=(10, 5))
    plt.plot(train_curve, label='Training Loss',   linewidth=2)
    plt.plot(val_curve,   label='Validation Loss', linewidth=2, linestyle='--')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss',  fontsize=12)
    plt.title('Training and Validation Loss Curves (Baseline)', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/stage2_training_curves.png', dpi=300)
    plt.close()
    print("Training curves saved to results/stage2_training_curves.png")

    # LR sweep bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    lr_labels = [r['Configuration'] for r in lr_results]
    lr_means  = [r['Mean Acc']      for r in lr_results]
    lr_stds   = [r['Std Acc']       for r in lr_results]

    ax.bar(lr_labels, lr_means, yerr=lr_stds, capsize=6, color='steelblue', alpha=0.85, edgecolor='black')
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Learning Rate Sweep', fontsize=14)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/stage2_lr_sweep.png', dpi=300)
    plt.close()

    # Momentum sweep bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    mom_labels = [r['Configuration'] for r in mom_results]
    mom_means  = [r['Mean Acc']      for r in mom_results]
    mom_stds   = [r['Std Acc']       for r in mom_results]

    ax.bar(mom_labels, mom_means, yerr=mom_stds, capsize=6, color='coral', alpha=0.85, edgecolor='black')
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Momentum Sweep', fontsize=14)
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/stage2_momentum_sweep.png', dpi=300)
    plt.close()

    # Init comparison bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    init_labels = [r['Configuration'] for r in init_results]
    init_means  = [r['Mean Acc']      for r in init_results]
    init_stds   = [r['Std Acc']       for r in init_results]

    ax.bar(init_labels, init_means, yerr=init_stds, capsize=6,color='mediumseagreen', alpha=0.85, edgecolor='black')
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Weight Initialization Comparison', fontsize=14)
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/stage2_init_comparison.png', dpi=300)
    plt.close()
    print("Stage 2 plots saved.")

    # record how long stage 2 took
    stage_times['Stage 2'] = time.time() - t0

    # STAGE 3: Architecture Selection and Regularization
    # trying out different dropout rates and weight decay values
    # to see if regularization helps with limited labeled data
    print("\n" + "-"*60)
    print("[STAGE 3] Architecture Selection and Regularization")
    print("-"*60)

    # trying out different dropout rates and weight decay values to see what helps
    t0 = time.time()

    # dropout randomly turns off neurons during training to prevent overfitting
    # testing rates from 0 (no dropout) to 0.5 (half the neurons dropped)
    print("\nDropout regularization sweep:")
    dropout_results = []
    for dr in [0.0, 0.1, 0.25, 0.5]:
        print(f"dropout={dr}...")
        r = run_experiment(f"dropout={dr}", seeds, dropout=dr, epochs=epoches)
        dropout_results.append(r)
        print(f"-> {r['Mean Acc']:.2f}% ± {r['Std Acc']:.2f}%")

    # weight decay adds a penalty for large weights: L = L_CE + (lambda/2) * sum(w_i^2)
    # this encourages smaller weights which usually means simpler/more generalizable models
    print("\nWeight decay (L2) sweep:")
    wd_results = []
    for wd in [0.0, 1e-5, 1e-4, 1e-3, 1e-2]:
        print(f"weight_decay={wd}...")
        r = run_experiment(f"wd={wd}", seeds, weight_decay=wd, epochs=epoches)
        wd_results.append(r)
        print(f"-> {r['Mean Acc']:.2f}% ± {r['Std Acc']:.2f}%")

    # save all regularization results
    df3 = pd.DataFrame(dropout_results + wd_results)
    df3.to_csv('results/stage3_regularization.csv', index=False)
    print("\nStage 3 results saved to results/stage3_regularization.csv")

    # Dropout comparison bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    dr_labels = [r['Configuration'] for r in dropout_results]
    dr_means  = [r['Mean Acc']      for r in dropout_results]
    dr_stds   = [r['Std Acc']       for r in dropout_results]

    ax.bar(dr_labels, dr_means, yerr=dr_stds, capsize=6,color='mediumpurple', alpha=0.85, edgecolor='black')
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Dropout Rate Comparison', fontsize=14)
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/stage3_dropout_plot.png', dpi=300)
    plt.close()

    # Weight decay comparison bar chart
    fig, ax = plt.subplots(figsize=(9, 5))
    wd_labels = [r['Configuration'] for r in wd_results]
    wd_means  = [r['Mean Acc']      for r in wd_results]
    wd_stds   = [r['Std Acc']       for r in wd_results]
    
    ax.bar(wd_labels, wd_means, yerr=wd_stds, capsize=6,color='darkorange', alpha=0.85, edgecolor='black')
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Weight Decay (L2) Comparison', fontsize=14)
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/stage3_wd_plot.png', dpi=300)
    plt.close()
    print("Stage 3 plots saved.")

    # record how long stage 3 took
    stage_times['Stage 3'] = time.time() - t0

    # STAGE 4: Semi-Supervised Learning
    # this is where we use the unlabeled data to help improve
    # the model using consistency regularization
    print("\n" + "-"*60)
    print("[STAGE 4] Semi-Supervised Learning (Consistency Regularization)")
    print("-"*60)

    t0 = time.time()

    # first train with just the labeled data (20%) using best hyperparams from stage 2/3
    # this gives us a baseline to compare the semi-supervised method against
    print("\nSupervised baseline (20% labeled):")
    r_sup = run_experiment("Supervised (20% labeled)", seeds, use_zscore=True, dropout=0.1, weight_decay=1e-5,semi_supervised=False, labeled_fraction=0.2,epochs=epoches)
    print(f"-> {r_sup['Mean Acc']:.2f}% ± {r_sup['Std Acc']:.2f}%")

    # now train with labeled data + unlabeled data using consistency regularization
    # the model should predict the same thing for an image and its augmented version
    print("\nSemi-supervised (20% labeled + 80% unlabeled):")
    r_semi = run_experiment("Semi-Supervised (20% labeled)", seeds,use_zscore=True, dropout=0.1, weight_decay=1e-5,semi_supervised=True, labeled_fraction=0.2,epochs=epoches)
    print(f"-> {r_semi['Mean Acc']:.2f}% ± {r_semi['Std Acc']:.2f}%")

    # save supervised vs semi-supervised comparison
    df4 = pd.DataFrame([r_sup, r_semi])
    df4.to_csv('results/stage4_semisupervised.csv', index=False)
    print("\nStage 4 results saved to results/stage4_semisupervised.csv")

    # side-by-side comparison of loss curves for supervised vs semi-supervised
    # want to see how the consistency loss affects training
    print("\nGenerating Stage 4 training dynamics plot...")
    _, _, sup_train,  sup_val, _  = train_model(seed=1, use_zscore=True, dropout=0.1, weight_decay=1e-5,semi_supervised=False, labeled_fraction=0.2, epochs=epoches)
    _, _, semi_train, semi_val, _ = train_model(seed=1, use_zscore=True, dropout=0.1, weight_decay=1e-5,semi_supervised=True,  labeled_fraction=0.2, epochs=epoches)

    # plot training loss on the left and validation loss on the right
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # left subplot: training loss
    axes[0].plot(sup_train,  label='Supervised',      linewidth=2)
    axes[0].plot(semi_train, label='Semi-Supervised', linewidth=2, linestyle='--')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Training Loss', fontsize=12)
    axes[0].set_title('Training Loss: Supervised vs Semi-Supervised', fontsize=13)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # right subplot: validation loss
    axes[1].plot(sup_val,  label='Supervised',      linewidth=2)
    axes[1].plot(semi_val, label='Semi-Supervised', linewidth=2, linestyle='--')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Validation Loss', fontsize=12)
    axes[1].set_title('Validation Loss: Supervised vs Semi-Supervised', fontsize=13)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/stage4_training_dynamics.png', dpi=300)
    plt.close()
    print("Stage 4 training dynamics plot saved.")

    # record how long stage 4 took
    stage_times['Stage 4'] = time.time() - t0
    
    # STAGE 5: Ablation Study
    # adding one component at a time to see what actually matters
    # starting from a bare minimum baseline and building up
    print("\n" + "-"*60)
    print("[STAGE 5] Ablation Study")
    print("-"*60)

    # ablation study add one component at a time to see what actually matters
    t0 = time.time()
    ablation = []

    # 1. Baseline: min-max scaling, default init, no regularization, 10% labeled
    # this is the worst-case scenario basically
    print("1/7 Baseline (min-max, no reg, 10% labeled)...")
    r1 = run_experiment("Baseline", seeds,use_zscore=False, labeled_fraction=0.1, epochs=epoches)
    ablation.append(r1)

    # 2. Add z-score preprocessing
    print("2/7 + Z-Score Preprocessing...")
    r2 = run_experiment("+ Preprocessing", seeds,use_zscore=True, labeled_fraction=0.1, epochs=epoches)
    ablation.append(r2)

    # 3. He initialization (already default; shown for completeness)
    print("3/7 + He Initialization...")
    r3 = run_experiment("+ He Init", seeds,use_zscore=True, init_method='he',labeled_fraction=0.1, epochs=epoches)
    ablation.append(r3)

    # 4. Add dropout regularization (best rate from Stage 3)
    print("4/7 + Dropout (p=0.1)...")
    r4 = run_experiment("+ Dropout", seeds,use_zscore=True, dropout=0.1,labeled_fraction=0.1, epochs=epoches)
    ablation.append(r4)

    # 5. Add weight decay (best lambda from Stage 3)
    print("5/7 + Weight Decay (1e-5)...")
    r5 = run_experiment("+ Weight Decay", seeds,use_zscore=True, dropout=0.1, weight_decay=1e-5,labeled_fraction=0.1, epochs=epoches)
    ablation.append(r5)

    # 6. Add semi-supervised learning
    print("6/7 + Semi-Supervised Learning...")
    r6 = run_experiment("+ Semi-Supervised", seeds,use_zscore=True, dropout=0.1, weight_decay=1e-5,semi_supervised=True, labeled_fraction=0.1,epochs=epoches)
    ablation.append(r6)

    # 7. Fully supervised upper bound (100% labels)
    print("7/7 Fully Supervised (100% labeled)...")
    r7 = run_experiment("Fully Supervised", seeds,use_zscore=True, dropout=0.1, weight_decay=1e-5,labeled_fraction=1.0, epochs=epoches)
    ablation.append(r7)

    # Build ablation table
    baseline_acc  = ablation[0]['Mean Acc']
    ablation_table = []
    for i, r in enumerate(ablation):
        # calculate how much each component improved over the baseline
        improvement = r['Mean Acc'] - baseline_acc if i > 0 else 0
        sign = "+" if improvement >= 0 else ""
        ablation_table.append({'Configuration': r['Configuration'],'Test Accuracy': f"{r['Mean Acc']:.2f} ± {r['Std Acc']:.2f}",'Improvement':   "—" if i == 0 else f"{sign}{improvement:.2f}%"})

    # print and save the ablation results
    df5 = pd.DataFrame(ablation_table)
    print("\n" + "="*60)
    print("ABLATION RESULTS")
    print("="*60)
    print(df5.to_string(index=False))
    df5.to_csv('results/stage5_ablation.csv', index=False)

    # paired t-test to check if the improvement is actually significant or just luck
    # using alpha = 0.05 as the significance threshold
    t_stat, p_val = stats.ttest_rel(ablation[5]['Raw'], ablation[0]['Raw'])
    print(f"\nPaired t-test (Semi-Supervised vs Baseline):")
    print(f"t-statistic = {t_stat:.4f}")
    print(f"p-value     = {p_val:.4f}")
    print(f"Significant at alpha=0.05: {'YES' if p_val < 0.05 else 'NO'}")

    # Also test full pipeline vs baseline
    t_stat2, p_val2 = stats.ttest_rel(ablation[6]['Raw'], ablation[0]['Raw'])
    print(f"\nPaired t-test (Fully Supervised vs Baseline):")
    print(f"t-statistic = {t_stat2:.4f}")
    print(f"p-value     = {p_val2:.4f}")
    print(f"Significant at alpha=0.05: {'YES' if p_val2 < 0.05 else 'NO'}")

    # save t-test results to csv
    ttest_df = pd.DataFrame([
        {
            'Test': 'Semi-Supervised vs Baseline',
            't_statistic': t_stat,
            'p_value': p_val,
            'significant_at_0.05': p_val < 0.05
        },
        {
            'Test': 'Fully Supervised vs Baseline',
            't_statistic': t_stat2,
            'p_value': p_val2,
            'significant_at_0.05': p_val2 < 0.05
        }
    ])
    ttest_df.to_csv('results/stage5_ttest.csv', index=False)
    print("\nT-test results saved to results/stage5_ttest.csv")

    # STAGE 5b: Varying Labeled Data Percentage
    # testing how accuracy changes when we have more or less
    # labeled data available
    print("\n" + "-"*60)
    print("[STAGE 5b] Varying Labeled Data Percentage")
    print("-"*60)

    # trying different amounts of labeled data to see how much we actually need
    # testing 5%, 10%, 25%, and 50% of training data being labeled
    fractions = [0.05, 0.10, 0.25, 0.50]
    acc_means, acc_stds = [], []
    labeled_data_rows   = []

    for frac in fractions:
        print(f"{int(frac*100)}% labeled...")
        accs = []
        # run with each seed and collect results
        for seed in seeds:
            acc, _, _, _, _ = train_model(seed=seed, use_zscore=True, dropout=0.1, weight_decay=1e-5,semi_supervised=True, labeled_fraction=frac, epochs=epoches)
            accs.append(acc)
            mean_acc = np.mean(accs)
            std_acc  = np.std(accs)
            acc_means.append(mean_acc)
            acc_stds.append(std_acc)
            labeled_data_rows.append({
                'Labeled Fraction':  frac,
                'Labeled Samples':   int(frac * 56000),
                'Mean Accuracy':     mean_acc,
                'Std Accuracy':      std_acc
            })
        print(f"-> {mean_acc:.2f}% ± {std_acc:.2f}%")

    # save labeled variation results
    df_labeled = pd.DataFrame(labeled_data_rows)
    df_labeled.to_csv('results/stage5_labeled_variation.csv', index=False)
    print("Labeled variation results saved to results/stage5_labeled_variation.csv")

    # plot accuracy vs labeled data percentage
    plt.figure(figsize=(10, 6))
    plt.errorbar([f * 100 for f in fractions], acc_means, yerr=acc_stds,marker='o', linewidth=2, markersize=8, capsize=5,color='steelblue', ecolor='gray')
    plt.xlabel('Labeled Data (%)', fontsize=12)
    plt.ylabel('Test Accuracy (%)', fontsize=12)
    plt.title('Test Accuracy vs. Labeled Data Percentage\n(Semi-Supervised Pipeline)',fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.xticks([f * 100 for f in fractions])
    plt.tight_layout()
    plt.savefig('results/accuracy_vs_labeled.png', dpi=300)
    plt.close()
    print("Accuracy vs labeled plot saved to results/accuracy_vs_labeled.png")

    # record how long stage 5 took
    stage_times['Stage 5'] = time.time() - t0

    # STAGE 5e: Computational Cost Analysis
    # logging how long each stage took so i can report it
    print("\n" + "-"*60)
    print("[STAGE 5e] Computational Cost Analysis")
    print("-"*60)

    # just logging how long everything took so i can put it in the report
    cost_rows = []
    for stage, t in stage_times.items():
        cost_rows.append({'Stage': stage, 'Wall Time (s)': round(t, 2)})
        print(f"{stage}: {t:.1f}s")

    # save computational costs to csv
    df_cost = pd.DataFrame(cost_rows)
    df_cost.to_csv('results/stage5_computational_cost.csv', index=False)
    print("Computational cost saved to results/stage5_computational_cost.csv")

    # Bar chart: computational cost per stage
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(df_cost['Stage'], df_cost['Wall Time (s)'],color=['steelblue', 'coral', 'mediumseagreen', 'mediumpurple', 'darkorange'],alpha=0.85, edgecolor='black')
    ax.set_ylabel('Wall Time (seconds)', fontsize=12)
    ax.set_title('Computational Cost per Pipeline Stage', fontsize=14)
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/stage5_computational_cost.png', dpi=300)
    plt.close()
    print("Computational cost plot saved.")

    # STAGE 6 (BONUS): Multiple SSL Methods & Visualizations
    # comparing consistency regularization vs pseudo-labeling
    # and also doing per-class accuracy analysis
    print("\n" + "="*60)
    print("[STAGE 6] BONUSES: Multiple SSL Methods & Visualizations")
    print("="*60)

    # --- SSL Method Comparison ---
    # bonus: comparing my two ssl methods to see which one is better
    print("\nComparing Semi-Supervised Methods (10% Labeled)...")
    ssl_consistency = run_experiment('Consistency Reg.', seeds, use_zscore=True, dropout=0.1, weight_decay=1e-5,semi_supervised=True, ssl_method='consistency',labeled_fraction=0.1, epochs=epoches)
    ssl_pseudo = run_experiment('Pseudo-Labeling', seeds, use_zscore=True, dropout=0.1, weight_decay=1e-5,semi_supervised=True, ssl_method='pseudo',labeled_fraction=0.1, epochs=epoches)
    
    # save comparison results
    bonus_df = pd.DataFrame([ssl_consistency, ssl_pseudo])
    bonus_df.to_csv('results/bonus_ssl_comparison.csv', index=False)
    print("SSL method comparison saved to results/bonus_ssl_comparison.csv")

    # Bar chart: SSL Method Comparison
    plt.figure(figsize=(8, 5))
    bars = plt.bar(bonus_df['Configuration'], bonus_df['Mean Acc'],color=['mediumpurple', 'lightseagreen'], alpha=0.8, edgecolor='black')
    plt.ylabel('Mean Test Accuracy (%)')
    plt.title('Comparison of Semi-Supervised Learning Methods\n(10% Labeled Data)')
    plt.ylim(bonus_df['Mean Acc'].min() - 2, bonus_df['Mean Acc'].max() + 1)
    
    # add text labels on each bar
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.1, f"{yval:.2f}%", ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('results/bonus_ssl_compare_plot.png', dpi=300)
    plt.close()

    # per-class accuracy i want to see which types of clothes the model struggles with
    # some classes like shirt and t-shirt look really similar so the model probably confuses them
    print("\nGenerating Per-Class Accuracy Analysis...")
    class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    full_pipeline_res = run_experiment('Full Pipeline', seeds, use_zscore=True, dropout=0.1, weight_decay=1e-5,semi_supervised=True, labeled_fraction=0.1, epochs=epoches)
    per_class_accs = full_pipeline_res['Class Accs']
    
    # bar chart showing accuracy for each clothing class
    plt.figure(figsize=(12, 6))
    plt.bar(class_names, per_class_accs, color='steelblue', alpha=0.7, edgecolor='black')
    plt.xticks(rotation=45)
    plt.ylabel('Accuracy (%)')
    plt.title('Per-Class Accuracy for Full Semi-Supervised Pipeline (10% Labeled)')
    plt.grid(axis='y', alpha=0.3)
    
    # add accuracy labels on top of each bar
    for i, v in enumerate(per_class_accs):
        plt.text(i, v + 0.5, f"{v:.1f}%", ha='center')
        
    plt.tight_layout()
    plt.savefig('results/bonus_per_class_accuracy.png', dpi=300)
    plt.close()
    print("Per-class accuracy plot saved to results/bonus_per_class_accuracy.png")
