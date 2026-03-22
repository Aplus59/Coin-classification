
import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torch.utils.data import Subset


def resolve_image_path(img_dir, img_id):
    pattern = os.path.join(img_dir, f"{img_id}*")
    matches = [p for p in glob.glob(pattern) if os.path.isfile(p)]

    if not matches:
        return None
    return matches[0]


def is_valid_image(img_path):
    if img_path is None or not os.path.exists(img_path):
        return False

    try:
        with Image.open(img_path) as img:
            img.verify()
        with Image.open(img_path) as img:
            img.convert("RGB")
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def clean_dataframe(df, img_dir, has_label=True):
    valid_rows = []
    removed_rows = []

    for _, row in df.iterrows():
        img_id = row["Id"]
        img_path = resolve_image_path(img_dir, img_id)

        if is_valid_image(img_path):
            row_dict = row.to_dict()
            row_dict["_img_path"] = img_path
            valid_rows.append(row_dict)
        else:
            removed_info = {
                "Id": img_id,
                "Class": row["Class"] if has_label and "Class" in row else None,
                "resolved_path": img_path
            }
            removed_rows.append(removed_info)
            print("[REMOVE]", removed_info)

    clean_df = pd.DataFrame(valid_rows)
    removed_df = pd.DataFrame(removed_rows)

    return clean_df, removed_df


class AlexNet(nn.Module):
    def __init__(self, num_classes):
        super(AlexNet, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2)

        self.conv2 = nn.Conv2d(in_channels=96, out_channels=256, kernel_size=5, stride=1, padding=2)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2)

        self.conv3 = nn.Conv2d(in_channels=256, out_channels=384, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(in_channels=384, out_channels=384, kernel_size=3, stride=1, padding=1)
        self.conv5 = nn.Conv2d(in_channels=384, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=2)

        self.fc1 = nn.Linear(256 * 6 * 6, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, num_classes)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool1(self.relu(self.conv1(x)))
        x = self.pool2(self.relu(self.conv2(x)))
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        x = self.pool3(self.relu(self.conv5(x)))

        x = torch.flatten(x, 1)

        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.relu(self.fc2(x)))
        x = self.fc3(x)
        return x


class CoinTestDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        raw_df = pd.read_csv(csv_file)
        clean_df, removed_df = clean_dataframe(raw_df, img_dir, has_label=False)

        self.df = clean_df.reset_index(drop=True)
        self.removed_df = removed_df
        self.img_dir = img_dir
        self.transform = transform

        print(f"[TEST] valid images: {len(self.df)}")
        print(f"[TEST] removed images: {len(self.removed_df)}")

        if len(self.removed_df) > 0:
            self.removed_df.to_csv("removed_test_images.csv", index=False)
            print("[TEST] saved removed list to removed_test_images.csv")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_id = self.df.iloc[idx]["Id"]
        img_path = self.df.iloc[idx]["_img_path"]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, img_id


class CoinTrainDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        raw_df = pd.read_csv(csv_file)
        clean_df, removed_df = clean_dataframe(raw_df, img_dir, has_label=True)

        self.df = clean_df.reset_index(drop=True)
        self.removed_df = removed_df
        self.img_dir = img_dir
        self.transform = transform

        self.classes = sorted(self.df["Class"].unique())
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.idx_to_class = {idx: cls_name for cls_name, idx in self.class_to_idx.items()}

        print(f"[TRAIN] valid images: {len(self.df)}")
        print(f"[TRAIN] removed images: {len(self.removed_df)}")

        if len(self.removed_df) > 0:
            self.removed_df.to_csv("removed_train_images.csv", index=False)
            print("[TRAIN] saved removed list to removed_train_images.csv")

    def __len__(self):
        return len(self.df)

    def get_num_classes(self):
        return len(self.classes)

    def __getitem__(self, idx):
        img_class = self.df.iloc[idx]["Class"]
        img_path = self.df.iloc[idx]["_img_path"]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = self.class_to_idx[img_class]
        label = torch.tensor(label, dtype=torch.long)

        return image, label


def evaluate_model(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "kaggle")

    TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
    TEST_CSV = os.path.join(DATA_DIR, "test.csv")
    TRAIN_DIR = os.path.join(DATA_DIR, "train")
    TEST_DIR = os.path.join(DATA_DIR, "test")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(227, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((227, 227)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
    ])


    base_dataset = CoinTrainDataset(
        csv_file=TRAIN_CSV,
        img_dir=TRAIN_DIR,
        transform=None
    )

    classes = base_dataset.classes
    num_classes = base_dataset.get_num_classes()

    dataset_len = len(base_dataset)
    train_size = int(0.8 * dataset_len)
    val_size = dataset_len - train_size

    indices = torch.randperm(
        dataset_len,
        generator=torch.Generator().manual_seed(42)
    ).tolist()

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_full_dataset = CoinTrainDataset(
        csv_file=TRAIN_CSV,
        img_dir=TRAIN_DIR,
        transform=train_transform
    )

    val_full_dataset = CoinTrainDataset(
        csv_file=TRAIN_CSV,
        img_dir=TRAIN_DIR,
        transform=val_transform
    )

    train_dataset = Subset(train_full_dataset, train_indices)
    val_dataset = Subset(val_full_dataset, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # # test_dataset chỉ để suy luận vì không có label
    # test_dataset = CoinTestDataset(
    #     csv_file=TEST_CSV,
    #     img_dir=TEST_DIR,
    #     transform=transform
    # )

    # test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    num_classes = train_full_dataset.get_num_classes()
    net = AlexNet(num_classes=num_classes).to(device)

    print("Number of classes:", num_classes)

    images, labels = next(iter(train_loader))
    print("Train batch images shape:", images.shape)
    print("Train batch labels shape:", labels.shape)

    val_images, val_labels = next(iter(val_loader))
    print("Val batch images shape:", val_images.shape)
    print("Val batch labels shape:", val_labels.shape)

    # test_images, test_ids = next(iter(test_loader))
    # print("Test batch images shape:", test_images.shape)
    # print("Test ids:", test_ids[:5])

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.005, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    nb_epoch = 40

    train_loss_list = []
    val_loss_list = []
    train_acc_list = []
    val_acc_list = []

    for epoch in range(nb_epoch):
        net.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / total
        train_acc = correct / total

        val_loss, val_acc = evaluate_model(net, val_loader, criterion, device)
        scheduler.step(val_loss)
        train_loss_list.append(train_loss)
        val_loss_list.append(val_loss)
        train_acc_list.append(train_acc)
        val_acc_list.append(val_acc)

        print(
            f"Epoch {epoch + 1}/{nb_epoch} | "
            f"train loss = {train_loss:.4f} | "
            f"train acc = {train_acc:.4f} | "
            f"val loss = {val_loss:.4f} | "
            f"val acc = {val_acc:.4f}"
        )
    torch.save({
        "nb_epoch": nb_epoch,
        "model": net.state_dict(),
        "train_loss_list": train_loss_list,
        "val_loss_list": val_loss_list,
        "train_acc_list": train_acc_list,
        "val_acc_list": val_acc_list,
        "class_to_idx": train_full_dataset.class_to_idx
    }, "modelNN.pth")

    print("Finished Training and saved the model as `modelNN.pth`")

    epochs = range(1, nb_epoch + 1)

    plt.figure(figsize=(12, 5))
    plt.plot(epochs, train_loss_list, marker='o', label="Train Loss")
    plt.plot(epochs, val_loss_list, marker='o', label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(12, 5))
    plt.plot(epochs, train_acc_list, marker='o', label="Train Accuracy")
    plt.plot(epochs, val_acc_list, marker='o', label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Train vs Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.show()

    final_val_loss, final_val_acc = evaluate_model(net, val_loader, criterion, device)
    print("Final validation loss: %.4f" % final_val_loss)
    print("Final validation accuracy: %.2f %%" % (100.0 * final_val_acc))

    class_correct = [0.0 for _ in range(num_classes)]
    class_total = [0.0 for _ in range(num_classes)]

    net.eval()
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = net(images)
            _, predicted = torch.max(outputs, 1)

            for label, pred in zip(labels, predicted):
                label_idx = label.item()
                class_total[label_idx] += 1
                if pred.item() == label_idx:
                    class_correct[label_idx] += 1

    # for i in range(num_classes):
    #     if class_total[i] > 0:
    #         print("Accuracy of %5s : %f %%" % (classes[i], 100.0 * class_correct[i] / class_total[i]))
    #     else:
    #         print("Accuracy of %5s : N/A" % (classes[i]))