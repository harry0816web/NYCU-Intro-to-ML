import torch
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from dataset import get_dataloaders

from models.ae_transformer import FrameAutoencoder
from trainers.ae_pretrainer import train_autoencoder_epoch

# --- Config ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
INPUT_DIM = 128
LATENT_DIM = 64

def run_knn_pipeline():
    # 1. Load Data
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE, root_dir='./data/Data/genres_original')
    
    # 2. Train the Autoencoder (The Unsupervised/Semi-supervised Part)
    # We use your teammate's class and training function
    ae_model = FrameAutoencoder(input_dim=INPUT_DIM, latent_dim=LATENT_DIM).to(DEVICE)
    
    print("🤖 Step 1: Training Autoencoder on ALL data...")
    # This function trains the AE to compress audio frames
    optimizer = torch.optim.Adam(ae_model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()
    EPOCHS_AE = 10
    for epoch in range(EPOCHS_AE):
        avg_loss = train_autoencoder_epoch(ae_model, train_loader, DEVICE, optimizer, criterion)
        print(f"AE Epoch {epoch+1}/{EPOCHS_AE}, Loss: {avg_loss:.4f}")
        
    # 3. Extract Features (The Bridge)
    print("\n🔍 Step 2: Extracting Compressed Features for k-NN...")
    ae_model.eval()
    
    X_features = []
    y_labels = []

    # Wrapper to handle the data shape mismatch
    # Your teammate's model expects [Batch, Time, Features] or [Batch*Time, Features]
    with torch.no_grad():
        for batch, labels in train_loader:
            batch = batch.to(DEVICE)
            # batch shape from loader: [Batch, Time, n_mels] where n_mels=128
            # Already in correct format [Batch, Time, Features]
            B, T, F = batch.shape
            
            # Flatten to [Batch*Time, Freq] so the linear AE can process it
            flat_input = batch.reshape(B*T, F)
            
            # Encode! We get 'z' (the compressed latent vector)
            _, z = ae_model(flat_input) 
            
            # z shape: [Batch*Time, 64]
            # We need one vector per SONG, not per frame. 
            # Strategy: Average all frames in the song.
            z = z.reshape(B, T, -1)     # [32, 640, 64]
            song_vectors = z.mean(dim=1) # [32, 64] (Average over time)
            
            X_features.append(song_vectors.cpu().numpy())
            y_labels.append(labels.numpy())

    X = np.concatenate(X_features)
    y = np.concatenate(y_labels)

    # 4. Train k-NN (The Classifier)
    print(f"\n🧠 Step 3: Training k-NN on {len(X)} songs...")
    
    # Simulate Semi-Supervised: Pretend we only have labels for 20% of data
    # (But remember: The AE already saw 100% of the data in Step 1!)
    split = int(0.2 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]
    
    knn = KNeighborsClassifier(n_neighbors=7)
    knn.fit(X_train, y_train)
    
    # 5. Evaluate
    preds = knn.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"🎉 Final Accuracy with AE + k-NN: {acc*100:.2f}%")

    # OPTIONAL: Genre Decomposition (Probability output)
    print("\nExample Genre Decomposition (First Test Song):")
    probs = knn.predict_proba(X_test[:1])
    print(probs) # Shows % likelihood for each genre

if __name__ == "__main__":
    run_knn_pipeline()
