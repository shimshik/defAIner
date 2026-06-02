import os
import time
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import confusion_matrix, f1_score, classification_report
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from pathlib import Path


DATASET_PATH = r"C:/"  #ur path to dataset
TRAIN_DIR = os.path.join(DATASET_PATH, "train")
VAL_DIR = os.path.join(DATASET_PATH, "validation")
TEST_DIR = os.path.join(DATASET_PATH, "test")

NUM_CLASSES = 5
BATCH_SIZE = 32
NUM_EPOCHS = 1
NUM_EPOCHS_C = 1
LEARNING_RATE_A = 1e-3
LEARNING_RATE_B = 1e-4
LEARNING_RATE_C = 1e-3

WORK_DIR = "./Lab_Finetuning_Results"
CKPT_DIR = os.path.join(WORK_DIR, "checkpoints")
LOG_DIR = os.path.join(WORK_DIR, "runs")
FIG_DIR = os.path.join(WORK_DIR, "figures")

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Устройство: {DEVICE}')


print("\n=== ПРОВЕРКА СТРУКТУРЫ ДАТАСЕТА ===")
print(f"Путь к датасету: {DATASET_PATH}")

for split in ['train', 'validation', 'test']:
    split_path = os.path.join(DATASET_PATH, split)
    if os.path.exists(split_path):
        classes = [d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))]
        print(f"{split}: найдено {len(classes)} классов: {classes[:3]}...")
    else:
        print(f"ОШИБКА: папка {split_path} не найдена")
        exit(1)


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


print("\n=== ЗАГРУЗКА ДАННЫХ ===")
train_ds = torchvision.datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
val_ds = torchvision.datasets.ImageFolder(VAL_DIR, transform=val_transform)
test_ds = torchvision.datasets.ImageFolder(TEST_DIR, transform=val_transform)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

classes = train_ds.classes
print(f"Классы: {classes}")
print(f"Train: {len(train_ds)} фото")
print(f"Val: {len(val_ds)} фото")
print(f"Test: {len(test_ds)} фото")

def make_model_A():
    """Feature Extraction — заморожен весь backbone"""
    model = torchvision.models.resnet18(weights='IMAGENET1K_V1')
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(512, NUM_CLASSES)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[A] Обучаемых параметров: {trainable:,}')
    return model


def make_model_B():
    """Fine-tuning — разморожены layer3, layer4 и fc"""
    model = torchvision.models.resnet18(weights='IMAGENET1K_V1')
    for param in model.parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        if any(layer in name for layer in ['layer3', 'layer4', 'fc']):
            param.requires_grad = True
    model.fc = nn.Linear(512, NUM_CLASSES)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[B] Обучаемых параметров: {trainable:,}')
    return model


def make_model_C():
    """Обучение с нуля — случайная инициализация"""
    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(512, NUM_CLASSES)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[C] Обучаемых параметров: {trainable:,}')
    return model


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc='Train', leave=False):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


def run_training(strategy, model, lr, num_epochs, train_loader, val_loader):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    writer = SummaryWriter(log_dir=f'{LOG_DIR}/strategy_{strategy}')

    best_val_acc = 0.0
    best_epoch = 0
    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        scheduler.step()

        writer.add_scalars('Loss', {f'{strategy}_train': train_loss, f'{strategy}_val': val_loss}, epoch)
        writer.add_scalars('Accuracy', {f'{strategy}_train': train_acc, f'{strategy}_val': val_acc}, epoch)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), f'{CKPT_DIR}/best_{strategy}.pth')

        if epoch % 5 == 0 or epoch == 1:
            print(
                f'[{epoch:02d}/{num_epochs}] train_loss={train_loss:.4f} train_acc={train_acc:.3f} | val_loss={val_loss:.4f} val_acc={val_acc:.3f}')

    elapsed = (time.time() - start_time) / 60
    writer.close()
    print(f'>>> Стратегия {strategy}: best val_acc={best_val_acc:.4f} (epoch {best_epoch}), время={elapsed:.1f} мин')
    return best_val_acc




def load_model(strategy):
    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(512, NUM_CLASSES)
    model.load_state_dict(torch.load(f'{CKPT_DIR}/best_{strategy}.pth', map_location=DEVICE))
    return model.to(DEVICE).eval()


@torch.no_grad()
def get_predictions(model, test_loader):
    all_preds, all_labels = [], []
    for images, labels in test_loader:
        preds = model(images.to(DEVICE)).argmax(1).cpu()
        all_preds.extend(preds.numpy())
        all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


def plot_confusion_matrix(cm, classes, strategy):
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.set_yticklabels(classes)

    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'), ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black')

    ax.set_ylabel('Истинный класс')
    ax.set_xlabel('Предсказанный класс')
    ax.set_title(f'Confusion Matrix - Стратегия {strategy}')
    plt.tight_layout()
    save_path = os.path.join(FIG_DIR, f'confusion_matrix_{strategy}.png')
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f'Сохранено: {save_path}')

def main():
    results = {}

    # Стратегия A
    print("\n" + "=" * 60)
    print("СТРАТЕГИЯ A — Feature Extraction")
    print("=" * 60)
    model_A = make_model_A()
    run_training("A", model_A, LEARNING_RATE_A, NUM_EPOCHS, train_loader, val_loader)

    # Стратегия B
    print("\n" + "=" * 60)
    print("СТРАТЕГИЯ B — Fine-tuning")
    print("=" * 60)
    model_B = make_model_B()
    run_training("B", model_B, LEARNING_RATE_B, NUM_EPOCHS, train_loader, val_loader)

    # Стратегия C
    print("\n" + "=" * 60)
    print("СТРАТЕГИЯ C — From Scratch")
    print("=" * 60)
    model_C = make_model_C()
    run_training("C", model_C, LEARNING_RATE_C, NUM_EPOCHS_C, train_loader, val_loader)

    # Оценка на тесте
    print("\n" + "=" * 60)
    print("ОЦЕНКА НА ТЕСТОВОЙ ВЫБОРКЕ")
    print("=" * 60)

    for strategy in ['A', 'B', 'C']:
        print(f"\n{'=' * 40}")
        print(f"Стратегия {strategy}")
        print(f"{'=' * 40}")
        model = load_model(strategy)
        labels_true, preds = get_predictions(model, test_loader)
        acc = (labels_true == preds).mean()
        f1 = f1_score(labels_true, preds, average='macro')
        cm = confusion_matrix(labels_true, preds)
        results[strategy] = {'acc': acc, 'f1': f1}

        print(f'Test Accuracy : {acc:.4f}')
        print(f'Test F1 macro : {f1:.4f}')
        print(classification_report(labels_true, preds, target_names=classes))
        plot_confusion_matrix(cm, classes, strategy)

    # Итоговая таблица
    print("\n" + "=" * 60)
    print("ИТОГОВАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
    print("=" * 60)
    print(f"{'Метрика':<20} {'Feature Extraction (A)':<25} {'Fine-tuning (B)':<20} {'From Scratch (C)'}")
    print("-" * 80)
    print(f"{'Test Accuracy':<20} {results['A']['acc']:<25.4f} {results['B']['acc']:<20.4f} {results['C']['acc']:.4f}")
    print(f"{'Test F1-score':<20} {results['A']['f1']:<25.4f} {results['B']['f1']:<20.4f} {results['C']['f1']:.4f}")

    print(f"\nРезультаты сохранены в: {WORK_DIR}")
    print(f"\nДля просмотра TensorBoard выполните в терминале:")
    print(f"tensorboard --logdir={LOG_DIR}")


if __name__ == "__main__":
    main()
