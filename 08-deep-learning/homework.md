## Homework 8

In this homework we build a small PyTorch model that classifies curly and
straight hair. Download the fixed archive from the course repository and
extract it in this directory:

```bash
wget https://github.com/SVizor42/ML_Zoomcamp/releases/download/straight-curly-data/data.zip
sha256sum data.zip
unzip -q data.zip
```

Loaded with `torchvision.datasets.ImageFolder("data/train")` and
`ImageFolder("data/test")`. Working notebook: `08-deep-learning/hw08.py` (marimo).

The archive assigns `curly=0` and `straight=1` because the class directories
are sorted alphabetically. The held-out evaluation split is never augmented and
never re-split.

### Environment

On macOS arm64 the pinned `requirements-cpu.txt` of the course does not
resolve: the `torch==2.9.0+cpu` wheels only exist for Linux and Windows. The
local pins used here (`requirements-macos-cpu.txt`, standard PyPI wheels; the
script fixes `device = torch.device("cpu")` anyway):

```
torch==2.9.0
torchvision==0.24.0
numpy==2.3.3
Pillow==11.3.0
```

### Reproducibility rules

* `SEED = 42` everywhere: `random.seed`, `np.random.seed`, `torch.manual_seed`,
  `torch.use_deterministic_algorithms(True)`, cudnn deterministic, no cudnn
  benchmark.
* Training loader with its own fixed generator
  (`torch.Generator().manual_seed(SEED)`), `num_workers=0` in both loaders.
* `torch.set_num_threads(2)` to match the reference conditions.

### Data preparation

```python
evaluation_transform = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_dataset = datasets.ImageFolder("data/train", transform=evaluation_transform)
evaluation_dataset = datasets.ImageFolder("data/test", transform=evaluation_transform)
```

### Solution

```python
loader_generator = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(train_dataset, batch_size=20, shuffle=True,
                          num_workers=0, generator=loader_generator)
evaluation_loader = DataLoader(evaluation_dataset, batch_size=20,
                               shuffle=False, num_workers=0)
```

### Question 1: loss

The model emits one logit and the loss applies the stable
sigmoid-plus-binary-cross-entropy in one step.

- `nn.MSELoss()`
- `nn.BCEWithLogitsLoss()`
- `nn.CrossEntropyLoss()`
- `nn.CosineEmbeddingLoss()`

**Answer**: `nn.BCEWithLogitsLoss()`

### Question 2: number of parameters

```python
sum(p.numel() for p in model.parameters())
```

**Result**:

```
conv    3*32*3*3 + 32          =     896
hidden  64*313632 + 64         = 20072512
output  64*1 + 1               =      65
```

**Answer**: `20073473`

### Training metrics

10 epochs with the baseline transform, `model.eval()` + `torch.no_grad()` for
the evaluation pass, loss and accuracy averaged by number of examples:

```python
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            labels = labels.float().unsqueeze(1)
            logits = model(images)
            loss = criterion(logits, labels)
            loss_sum += loss.item() * images.size(0)
            correct += ((torch.sigmoid(logits) >= 0.5) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, correct / total
```

Both phases share one `train_phase` helper (10 epochs each; the augmented phase
continues from the model state left by the baseline phase, model and optimizer
are not recreated):

```python
def train_phase(model, loader, evaluation_loader, criterion, optimizer, device):
    history = {"train_loss": [], "train_accuracy": [],
               "evaluation_loss": [], "evaluation_accuracy": []}
    for _ in range(EPOCHS_PER_PHASE):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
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
            model, evaluation_loader, criterion, device)
        history["train_loss"].append(loss_sum / total)
        history["train_accuracy"].append(correct / total)
        history["evaluation_loss"].append(evaluation_loss)
        history["evaluation_accuracy"].append(evaluation_accuracy)
    return history

train_hist = train_phase(model, train_loader, evaluation_loader, criterion, optimizer, device)
```

### Question 3: baseline training accuracy

```python
round(float(np.median(train_hist["train_accuracy"])), 2)
```

**Result**:

```
0.808125
```

**Answer**: `0.81`

### Question 4: baseline training loss std

```python
round(float(np.std(train_hist["train_loss"], ddof=0)), 3)
```

**Result**:

```
0.13934111434835827
```

**Answer**: `0.139`

### Data augmentation

Same model, same optimizer, same evaluation loader. Only the training
transform changes, and the augmented loader gets its own generator seeded with
`SEED + 1` (as in the course `reference_train.py`):

```python
train_transform_augmented = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.RandomRotation(50, interpolation=transforms.InterpolationMode.NEAREST),
    transforms.RandomResizedCrop(200, scale=(0.9, 1.0), ratio=(0.9, 1.1),
                                 interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

augmented_generator = torch.Generator().manual_seed(SEED + 1)
train_dataset_augmented = datasets.ImageFolder("data/train", transform=train_transform_augmented)
train_loader_augmented = DataLoader(train_dataset_augmented, batch_size=20, shuffle=True,
                                    num_workers=0, generator=augmented_generator)

train_hist_augmented = train_phase(model, train_loader_augmented, evaluation_loader,
                                   criterion, optimizer, device)
```

### Question 5: augmented evaluation loss

```python
round(float(np.mean(train_hist_augmented["evaluation_loss"])), 3)
```

**Result**:

```
0.575406909834093
```

**Answer**: `0.575`

### Question 6: augmented evaluation accuracy

Mean of the last five values (epochs 6-10):

```python
round(float(np.mean(train_hist_augmented["evaluation_accuracy"][5:])), 2)
```

**Result**:

```
0.7243781094527363
```

**Answer**: `0.72`

The notebook writes both history files to `runs/notebook/`. With the procedure
above they are byte-identical to the course `reference_train.py` output
(`runs/reference/`), used as the checker.

## Submit the results

- Submit your results here: https://courses.datatalks.club/ml-zoomcamp-2026/homework/hw08
- The two history JSON files (or the notebook that produced them) go with the
  submission; numeric answers use the precision stated in each question.
