import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Homework 8: Neural Networks and Deep Learning
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Reproducibility rules
    """)


@app.cell
def _():
    import random

    import numpy as np
    import torch

    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cpu")
    return SEED, device, np, torch


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Model and preprocessing
    """)


@app.cell
def _():
    from torchvision import transforms


    evaluation_transform = transforms.Compose([
        transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    return evaluation_transform, transforms


@app.cell
def _(evaluation_transform):
    from torchvision import datasets


    train_dataset = datasets.ImageFolder("data/train", transform=evaluation_transform)
    evaluation_dataset = datasets.ImageFolder("data/test", transform=evaluation_transform)
    return datasets, evaluation_dataset, train_dataset


@app.cell
def _(SEED, evaluation_dataset, torch, train_dataset):
    from torch.utils.data import DataLoader

    # In homework.md, this is present in the "Reproducibility rules" section, but for that, you first need to define train_dataset and evaluation_dataset, which in turn are not present in homeworkd.md, but rely on the transform snippet under the "Model and preprocessing" section
    loader_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=20,
        shuffle=True,
        num_workers=0,
        generator=loader_generator,
    )
    evaluation_loader = DataLoader(
        evaluation_dataset,
        batch_size=20,
        shuffle=False,
        num_workers=0,
    )
    return DataLoader, evaluation_loader, train_loader


@app.cell
def _():
    import torch.nn as nn


    class HairModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
            self.pool = nn.MaxPool2d(kernel_size=2)
            self.hidden = nn.Linear(32 * 99 * 99, 64)
            self.output = nn.Linear(64, 1)

        def forward(self, x):
            x = self.pool(nn.functional.relu(self.conv(x)))
            x = x.flatten(start_dim=1)
            x = nn.functional.relu(self.hidden(x))
            return self.output(x)

    return HairModel, nn


@app.cell
def _(HairModel, device, nn, torch):
    # This is not present in homework.md, but it is needed for the optimizer
    model = HairModel().to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.002,
        momentum=0.8,
    )
    return criterion, model, optimizer


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 1 — loss and output contract

    Which loss matches the model above?

    * nn.MSELoss()
    * nn.BCEWithLogitsLoss()
    * nn.CrossEntropyLoss()
    * nn.CosineEmbeddingLoss()

    There is one intended answer: the model emits one logit and the loss applies the stable sigmoid-plus-binary-cross-entropy operation.
    """)


@app.cell
def _(criterion):
    criterion.__class__


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 2 — parameter count

    What is the total number of trainable parameters? Count biases as well and use `sum(p.numel() for p in model.parameters())`.

    * 896
    * 11214912
    * 15896912
    * 20073473
    """)


@app.cell
def _(model):
    sum(p.numel() for p in model.parameters())


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Training metrics
    """)


@app.cell
def _(torch):
    EPOCHS_PER_PHASE = 10


    def evaluate(model, loader, criterion, device):
        model.eval()
        loss_sum = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in loader:
                images = images.to(device)
                labels = labels.float().unsqueeze(1).to(device)
    
                logits = model(images)
                loss = criterion(logits, labels)
    
                loss_sum += loss.item() * images.size(0)
                correct += ((torch.sigmoid(logits) >= 0.5) == labels).sum().item()
                total += labels.size(0)

        return loss_sum / total, correct / total


    def train_phase(model, loader, evaluation_loader, criterion, optimizer, device):
        history = {
            "train_loss": [],
            "train_accuracy": [],
            "evaluation_loss": [],
            "evaluation_accuracy": [],
        }

        for _ in range(EPOCHS_PER_PHASE):
            model.train()

            loss_sum = 0.0
            correct = 0
            total = 0

            for images, labels in loader:
                images = images.to(device)
                labels = labels.float().unsqueeze(1).to(device)
    
                optimizer.zero_grad()
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
    
                loss_sum += loss.item() * images.size(0)
                correct += ((torch.sigmoid(logits) >= 0.5) == labels).sum().item()
                total += labels.size(0)

            evaluation_loss, evaluation_accuracy = evaluate(
                model,
                evaluation_loader,
                criterion,
                device,
            )
            history["train_loss"].append(loss_sum / total)
            history["train_accuracy"].append(correct / total)
            history["evaluation_loss"].append(evaluation_loss)
            history["evaluation_accuracy"].append(evaluation_accuracy)

        return history

    return (train_phase,)


@app.cell
def _(
    criterion,
    device,
    evaluation_loader,
    model,
    optimizer,
    train_loader,
    train_phase,
):
    train_hist = train_phase(model, train_loader, evaluation_loader, criterion, optimizer, device)
    return (train_hist,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 3 — baseline accuracy

    Calculate the median of train_accuracy in history_baseline.json. Submit the value rounded to two decimal places. The grader accepts an absolute error of 0.05; the answer is not selected from a fixed option list.
    """)


@app.cell
def _(np, train_hist):
    import json
    from pathlib import Path


    out_dir = Path("runs/notebook")
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "history_baseline.json").write_text(
        json.dumps(train_hist, indent=2) + "\n"
    )

    np.median(train_hist["train_accuracy"])
    return json, out_dir


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Question 4 — baseline loss

    Calculate the population standard deviation of train_loss in history_baseline.json (for NumPy, use np.std(values, ddof=0)). Submit the value rounded to three decimal places. The grader accepts an absolute error of 0.02.
    """)


@app.cell
def _(np, train_hist):
    np.std(train_hist["train_loss"], ddof=0)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data augmentation

    Keep the same model and optimizer. Replace only the training transform with:
    """)


@app.cell
def _(transforms):
    train_transform_augmented = transforms.Compose([
        transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.RandomRotation(
            50,
            interpolation=transforms.InterpolationMode.NEAREST,
        ),
        transforms.RandomResizedCrop(
            200,
            scale=(0.9, 1.0),
            ratio=(0.9, 1.1),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    return (train_transform_augmented,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Do not recreate the model or optimizer. Train for 10 additional epochs and write only those ten epochs to `history_augmented.json`. Continue using the unchanged, deterministic `evaluation_dataset` and `evaluation_loader` for every evaluation.
    """)


@app.cell
def _(
    DataLoader,
    SEED,
    criterion,
    datasets,
    device,
    evaluation_loader,
    json,
    model,
    optimizer,
    out_dir,
    torch,
    train_phase,
    train_transform_augmented,
):
    # In https://github.com/DataTalksClub/machine-learning-zoomcamp/blob/main/cohorts/2026/homework/08-deep-learning/reference_train.py#L186, they change the seed
    augmented_generator = torch.Generator().manual_seed(SEED + 1)

    train_dataset_augmented = datasets.ImageFolder("data/train", transform=train_transform_augmented)
    train_loader_augmented = DataLoader(
        train_dataset_augmented,
        batch_size=20,
        shuffle=True,
        num_workers=0,
        generator=augmented_generator,
    )

    train_hist_augmented = train_phase(
        model,
        train_loader_augmented,
        evaluation_loader,
        criterion,
        optimizer,
        device
    )

    (out_dir / "history_augmented.json").write_text(
        json.dumps(train_hist_augmented, indent=2) + "\n"
    )
    return (train_hist_augmented,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 5 — augmented evaluation loss

    Calculate the mean of `evaluation_loss` in `history_augmented.json`. Submit the value rounded to three decimal places. The grader accepts an absolute error of 0.02.
    """)


@app.cell
def _(np, train_hist_augmented):
    np.mean(train_hist_augmented["evaluation_loss"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Question 6 — augmented evaluation accuracy

    Calculate the mean of the last five values in evaluation_accuracy in history_augmented.json (epochs 6 through 10 of the augmented phase). Submit the value rounded to two decimal places. The grader accepts an absolute error of 0.05.
    """)


@app.cell
def _(np, train_hist_augmented):
    np.mean(train_hist_augmented["evaluation_accuracy"][5:])


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
