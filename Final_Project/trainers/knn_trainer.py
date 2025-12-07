import os
import torch
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from tqdm import tqdm
from models.ae import FrameAutoencoder

def extract_features(loader, ae_model, device):
    ae_model.eval()
    features = []
    labels_list = []
    
    with torch.no_grad():
        for batch, labels in tqdm(loader, desc="Extracting Features"):
            batch = batch.to(device)
            # batch: [B, T, F]
            B, T, F = batch.shape
            x_flat = batch.reshape(B*T, F)
            z_flat = ae_model.encode(x_flat)
            z_seq = z_flat.reshape(B, T, -1) # [B, T, latent_dim]
            
            # Pooling strategy: Mean pooling over time
            # You can also try Max pooling or just flattening if T is fixed and small
            z_pooled = z_seq.mean(dim=1) # [B, latent_dim]
            
            features.append(z_pooled.cpu().numpy())
            labels_list.append(labels.numpy())
            
    return np.concatenate(features), np.concatenate(labels_list)

def train(args, train_loader, val_loader, test_loader, device):
    print("=== Training K-NN Classifier ===")
    ae = FrameAutoencoder(input_dim=128, latent_dim=64).to(device)
    if os.path.exists(args.ae_path):
        ae.load_state_dict(torch.load(args.ae_path, map_location=device))
        print(f"Loaded AE weights from {args.ae_path}")
    else:
        print("Error: Pretrained AE weights not found. Please run --mode pretrain_ae first.")
        return

    print("Extracting features...")
    X_train, y_train = extract_features(train_loader, ae, device)
    X_val, y_val = extract_features(val_loader, ae, device)
    X_test, y_test = extract_features(test_loader, ae, device)
    
    print(f"Features extracted. Train shape: {X_train.shape}")
    
    # Combine Train and Val for K-NN (optional, but usually good for non-DL models)
    # Or just use Train to fit and Val to tune K
    
    print(f"Fitting K-NN (k={args.n_neighbors})...")
    knn = KNeighborsClassifier(n_neighbors=args.n_neighbors)
    knn.fit(X_train, y_train)
    
    val_acc = accuracy_score(y_val, knn.predict(X_val))
    print(f"Validation Accuracy: {val_acc*100:.2f}%")
    
    test_acc = accuracy_score(y_test, knn.predict(X_test))
    print(f"Test Accuracy: {test_acc*100:.2f}%")
