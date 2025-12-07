import torch
import os
from dataset import get_dataloaders
from models.ae_transformer import FrameAutoencoder, MusicTransformerClassifier
from trainers.ae_transformer_trainer import train_autoencoder, train_classifier, evaluate

def main():
    # Configuration
    DATA_ROOT = './data/Data/genres_original'
    BATCH_SIZE = 32
    EPOCHS_AE = 10
    EPOCHS_CLF = 100
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {DEVICE}")
    
    # 1. Prepare Data
    if not os.path.exists(DATA_ROOT):
        print(f"Data directory not found at {DATA_ROOT}. Please download GTZAN dataset first.")
        return

    train_loader, val_loader, test_loader = get_dataloaders(DATA_ROOT, batch_size=BATCH_SIZE)
    
    # 2. Pretrain Autoencoder
    ae = FrameAutoencoder(input_dim=128, latent_dim=64)
    ae = train_autoencoder(ae, train_loader, DEVICE, epochs=EPOCHS_AE)
    
    # Save AE weights
    torch.save(ae.state_dict(), "ae_pretrained.pth")
    print("Autoencoder pretrained and saved.")
    
    # 3. Train Transformer Classifier
    clf = MusicTransformerClassifier(latent_dim=64, n_classes=10)
    # Increase epochs to 100 to ensure convergence, but save the best one to avoid overfitting
    train_classifier(ae, clf, train_loader, val_loader, DEVICE, epochs=EPOCHS_CLF, save_path="best_transformer_classifier.pth")
    
    # 4. Final Evaluation
    # Load the best model found during training
    print("Loading best model for evaluation...")
    clf.load_state_dict(torch.load("best_transformer_classifier.pth"))
    
    test_acc = evaluate(ae, clf, test_loader, DEVICE)
    print(f"Final Test Accuracy (Best Model): {test_acc:.2f}%")
    
    # Save final model
    torch.save(clf.state_dict(), "transformer_classifier.pth")

if __name__ == "__main__":
    main()
