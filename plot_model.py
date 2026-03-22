import os
import json
import torch
import matplotlib.pyplot as plt


def extract_history(checkpoint):
    history = None

    if isinstance(checkpoint, dict) and "history" in checkpoint:
        history = checkpoint["history"]
        train_loss = history.get("train_loss", history.get("train_loss_list"))
        val_loss = history.get("val_loss", history.get("val_loss_list"))
        train_acc = history.get("train_acc", history.get("train_acc_list"))
        val_acc = history.get("val_acc", history.get("val_acc_list"))
    else:
        train_loss = checkpoint.get("train_loss_list")
        val_loss = checkpoint.get("val_loss_list")
        train_acc = checkpoint.get("train_acc_list")
        val_acc = checkpoint.get("val_acc_list")

    return train_loss, val_loss, train_acc, val_acc


def plot_and_save_curves(train_loss, val_loss, train_acc, val_acc, output_path):
    if train_loss is None or val_loss is None or train_acc is None or val_acc is None:
        raise ValueError("Checkpoint does not contain full history.")

    if not (len(train_loss) == len(val_loss) == len(train_acc) == len(val_acc)):
        raise ValueError("History lists have different lengths.")

    epochs = range(1, len(train_loss) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, marker="o", label="Train Loss")
    plt.plot(epochs, val_loss, marker="o", label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_acc, marker="o", label="Train Acc")
    plt.plot(epochs, val_acc, marker="o", label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.show()


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "modelNN_best.pth")
    output_plot = os.path.join(base_dir, "train_val_curves_from_checkpoint.png")
    output_json = os.path.join(base_dir, "history_from_checkpoint.json")

    if not os.path.exists(model_path):
        print(f"Checkpoint not found: {model_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    checkpoint = torch.load(model_path, map_location=device)

    if not isinstance(checkpoint, dict):
        print("Invalid checkpoint format.")
        return

    train_loss, val_loss, train_acc, val_acc = extract_history(checkpoint)

    if any(x is None for x in [train_loss, val_loss, train_acc, val_acc]):
        print("No history found in checkpoint.")
        return

    print(f"Epochs: {len(train_loss)}")

    history_dict = {
        "train_loss": list(train_loss),
        "val_loss": list(val_loss),
        "train_acc": list(train_acc),
        "val_acc": list(val_acc),
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2, ensure_ascii=False)

    print(f"Saved JSON: {output_json}")

    plot_and_save_curves(
        train_loss=train_loss,
        val_loss=val_loss,
        train_acc=train_acc,
        val_acc=val_acc,
        output_path=output_plot
    )

    print(f"Saved plot: {output_plot}")


if __name__ == "__main__":
    main()