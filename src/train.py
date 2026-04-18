import argparse

import torch
import torch.nn as nn
import torch.optim as optim

from dataset import create_dataloaders
from model import SimpleCNN, print_model_summary
from utils import (
    MODELS_DIR,
    PLOTS_DIR,
    get_device,
    plot_training_history,
    save_json,
    set_seed,
)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def validate_one_epoch(model, dataloader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Train CNN (Dog vs Frog)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    args = parser.parse_args()

    set_seed(42)
    device = get_device()

    print("\n🚀 Starting Training Pipeline")
    print("🔥 Device:", device)

    train_loader, val_loader, _, class_names = create_dataloaders(
        batch_size=args.batch_size
    )

 
    model = SimpleCNN(num_classes=len(class_names)).to(device)
    print_model_summary(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_acc = 0.0
    model_save_path = MODELS_DIR / "best_cnn_model.pth"

    
    for epoch in range(args.epochs):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc = validate_one_epoch(
            model, val_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"\n Epoch [{epoch+1}/{args.epochs}]"
            f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}"
            f"\nVal Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

       
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_save_path)
            print(" New best model saved!")

   
    save_json(history, PLOTS_DIR / "training_history.json")
    save_json(class_names, MODELS_DIR / "class_names.json")

    plot_training_history(history, PLOTS_DIR / "training_curves.png")

    print("\n Training Complete")
    print(" Best Val Accuracy:", round(best_val_acc, 4))
    print(" Model saved at:", model_save_path)


if __name__ == "__main__":
    main()