import os
import glob
import torch
import torch.nn as nn
import pandas as pd
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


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


def get_classes_from_train_csv(train_csv):
    train_df = pd.read_csv(train_csv)
    classes = sorted(train_df["Class"].unique())
    return classes


def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "kaggle")

    TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
    TEST_CSV = os.path.join(DATA_DIR, "test.csv")
    TEST_DIR = os.path.join(DATA_DIR, "test")
    MODEL_PATH = os.path.join(BASE_DIR, "modelNN_best.pth")
    SUBMISSION_PATH = os.path.join(BASE_DIR, "submission.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    test_transform = transforms.Compose([
        transforms.Resize((227, 227)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    classes = get_classes_from_train_csv(TRAIN_CSV)
    num_classes = len(classes)
    idx_to_class = {idx: cls_name for idx, cls_name in enumerate(classes)}

    print("Number of classes:", num_classes)

    test_dataset = CoinTestDataset(
        csv_file=TEST_CSV,
        img_dir=TEST_DIR,
        transform=test_transform
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    net = AlexNet(num_classes=num_classes).to(device)

    checkpoint = torch.load(MODEL_PATH, map_location=device)

    if "model" in checkpoint:
        net.load_state_dict(checkpoint["model"])
    else:
        net.load_state_dict(checkpoint)

    net.eval()
    print(f"Loaded model from: {MODEL_PATH}")

    predictions = []

    with torch.no_grad():
        for images, img_ids in test_loader:
            images = images.to(device)
            outputs = net(images)
            _, predicted = torch.max(outputs, 1)

            for img_id, pred_idx in zip(img_ids, predicted):
                pred_class = idx_to_class[pred_idx.item()]
                predictions.append({
                    "Id": img_id,
                    "Class": pred_class
                })

    submission_df = pd.DataFrame(predictions)
    submission_df["Id"] = submission_df["Id"].astype(str)

    original_test_df = pd.read_csv(TEST_CSV, dtype={"Id": str})[["Id"]]
    original_test_df["Id"] = original_test_df["Id"].astype(str)

    submission_df = original_test_df.merge(submission_df, on="Id", how="left")

    submission_df.to_csv(SUBMISSION_PATH, index=False)
    print(f"Saved submission to: {SUBMISSION_PATH}")
    print(submission_df.head())


if __name__ == "__main__":
    main()