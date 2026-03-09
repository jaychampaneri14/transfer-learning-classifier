"""
Transfer Learning Classifier
Fine-tunes ResNet-18 and MobileNetV2 on a custom image dataset.
Demonstrates feature extraction vs full fine-tuning.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
from torchvision import models, transforms
import warnings
warnings.filterwarnings('ignore')

CLASSES = ['cat', 'dog', 'bird', 'fish', 'rabbit']


def create_synthetic_dataset(n_per_class=200, img_size=64, seed=42):
    """Generate synthetic colored images with class-distinguishable patterns."""
    torch.manual_seed(seed)
    X, y = [], []
    class_colors = [
        [0.8, 0.2, 0.2],   # cat: reddish
        [0.2, 0.5, 0.8],   # dog: blueish
        [0.2, 0.8, 0.2],   # bird: greenish
        [0.8, 0.8, 0.2],   # fish: yellowish
        [0.6, 0.2, 0.8],   # rabbit: purplish
    ]
    for cls_id, color in enumerate(class_colors):
        for _ in range(n_per_class):
            img = torch.zeros(3, img_size, img_size)
            for c in range(3):
                img[c] = color[c] + 0.2 * torch.randn(img_size, img_size)
            # Add class-specific pattern
            pattern_x = cls_id * 10 % img_size
            img[:, pattern_x:pattern_x+8, :] += 0.3
            X.append(img.clamp(0, 1))
            y.append(cls_id)
    X = torch.stack(X)
    y = torch.LongTensor(y)
    idx = torch.randperm(len(X))
    return X[idx], y[idx]


def get_model(model_name, num_classes, strategy='finetune'):
    """Load pretrained model with customized head."""
    if model_name == 'resnet18':
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )
        if strategy == 'feature_extract':
            for name, param in model.named_parameters():
                if 'fc' not in name:
                    param.requires_grad_(False)
    elif model_name == 'mobilenet_v2':
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, num_classes)
        )
        if strategy == 'feature_extract':
            for name, param in model.named_parameters():
                if 'classifier' not in name:
                    param.requires_grad_(False)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  {model_name} ({strategy}): {params:,} trainable params")
    return model


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total, correct, loss_sum = 0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        out  = model(X)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
        correct  += (out.argmax(1) == y).sum().item()
        total    += len(y)
    return loss_sum/len(loader), correct/total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        out  = model(X)
        loss_sum += criterion(out, y).item()
        correct  += (out.argmax(1) == y).sum().item()
        total    += len(y)
    return loss_sum/len(loader), correct/total


def run_experiment(model_name, strategy, X_train, y_train, X_test, y_test, device, epochs=15):
    print(f"\n  Experiment: {model_name} | {strategy}")
    try:
        model = get_model(model_name, len(CLASSES), strategy).to(device)
    except Exception as e:
        print(f"  Could not load pretrained weights (no internet?): {e}")
        print("  Training from scratch...")
        if model_name == 'resnet18':
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        else:
            model = models.mobilenet_v2(weights=None)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
        model = model.to(device)

    lr = 1e-3 if strategy == 'feature_extract' else 1e-4
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    tr_ld = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
    te_ld = DataLoader(TensorDataset(X_test,  y_test),  batch_size=32)

    history = []
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(model, tr_ld, optimizer, criterion, device)
        te_loss, te_acc = eval_epoch(model,  te_ld, criterion, device)
        scheduler.step()
        history.append({'tr_acc': tr_acc, 'te_acc': te_acc})
        if epoch % 5 == 0:
            print(f"    Epoch {epoch:2d}: Train={tr_acc:.3f}, Test={te_acc:.3f}")

    return model, history


def plot_comparison(all_histories, save_path='comparison.png'):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    colors = ['blue', 'green', 'red', 'orange']
    for (name, hist), color in zip(all_histories.items(), colors):
        tr = [h['tr_acc'] for h in hist]
        te = [h['te_acc'] for h in hist]
        ax1.plot(tr, color=color, linestyle='-',  lw=1.5, label=f'{name} (train)')
        ax1.plot(te, color=color, linestyle='--', lw=1.5, label=f'{name} (test)')
    ax1.set_title('Accuracy Comparison'); ax1.set_xlabel('Epoch'); ax1.legend(fontsize=7)
    ax1.grid(True, alpha=0.3)

    # Final test accuracy bar
    names = list(all_histories.keys())
    final_accs = [h[-1]['te_acc'] for h in all_histories.values()]
    ax2.bar(names, final_accs, color=colors[:len(names)], alpha=0.8)
    ax2.set_ylim(0, 1)
    ax2.set_title('Final Test Accuracy')
    ax2.set_ylabel('Accuracy')
    for i, v in enumerate(final_accs):
        ax2.text(i, v + 0.01, f'{v:.3f}', ha='center')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Comparison plot saved to {save_path}")


def visualize_features(model, X, y, device, save_path='features.png'):
    """Extract and visualize penultimate features."""
    model.eval()
    if hasattr(model, 'fc'):
        # ResNet
        hooks = []
        features_list = []
        def hook(module, input, output):
            features_list.append(output.detach().cpu())
        h = model.avgpool.register_forward_hook(hook)
    else:
        return

    with torch.no_grad():
        _ = model(X[:200].to(device))
    h.remove()

    if features_list:
        feats = features_list[0].view(len(features_list[0]), -1).numpy()
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        f2d = pca.fit_transform(feats)
        labels = y[:200].numpy()
        plt.figure(figsize=(8, 6))
        for cls_id, cls_name in enumerate(CLASSES):
            mask = labels == cls_id
            if mask.sum() > 0:
                plt.scatter(f2d[mask, 0], f2d[mask, 1], label=cls_name, s=30, alpha=0.7)
        plt.title('Transfer Learning Features (PCA)')
        plt.legend(); plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Feature visualization saved to {save_path}")


def main():
    print("=" * 60)
    print("TRANSFER LEARNING CLASSIFIER")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Classes: {CLASSES}")

    # Normalize to ImageNet stats for pretrained models
    X, y = create_synthetic_dataset(n_per_class=200, img_size=64)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    X_norm = (X - mean) / std

    split = int(len(X) * 0.8)
    X_tr, X_te = X_norm[:split], X_norm[split:]
    y_tr, y_te = y[:split],     y[split:]
    print(f"Train: {len(X_tr)}, Test: {len(X_te)}")

    experiments = [
        ('resnet18', 'feature_extract'),
        ('resnet18', 'finetune'),
        ('mobilenet_v2', 'feature_extract'),
        ('mobilenet_v2', 'finetune'),
    ]

    all_histories = {}
    best_acc = 0
    best_model = None

    for model_name, strategy in experiments:
        model, history = run_experiment(model_name, strategy, X_tr, y_tr, X_te, y_te, device, epochs=15)
        key = f"{model_name}_{strategy}"
        all_histories[key] = history
        final = history[-1]['te_acc']
        if final > best_acc:
            best_acc = final
            best_model = model

    print(f"\nBest test accuracy: {best_acc:.4f}")
    plot_comparison(all_histories)
    visualize_features(best_model, X_te, y_te, device)

    torch.save(best_model.state_dict(), 'best_transfer_model.pth')
    print("\nBest model saved to best_transfer_model.pth")
    print("\n✓ Transfer Learning Classifier complete!")


if __name__ == '__main__':
    main()
