"""
训练器封装
"""

import time
import torch
import torch.nn as nn
import numpy as np
from tensorboardX import SummaryWriter

from utils.metrics import compute_metrics, save_confusion_matrix


class Trainer:
    """
    模型训练器

    封装训练循环、验证、测试等功能
    """
    def __init__(self, model, optimizer, criterion, scheduler, early_stopper, device, model_name, dataset_name):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler
        self.early_stopper = early_stopper
        self.device = device
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.writer = SummaryWriter(f"{dataset_name}_{model_name}")
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'epoch_time': []
        }

    def train_epoch(self, trainloader):
        self.model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in trainloader:
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        train_loss = train_loss / len(trainloader.dataset)
        train_accuracy = 100 * train_correct / train_total
        return train_loss, train_accuracy

    def validate(self, valloader):
        self.model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in valloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_loss / len(valloader.dataset)
        val_accuracy = 100 * val_correct / val_total
        return val_loss, val_accuracy

    def train(self, epochs, trainloader, valloader, class_names, num_classes):
        for epoch in range(epochs):
            start = time.time()

            train_loss, train_acc = self.train_epoch(trainloader)
            val_loss, val_acc = self.validate(valloader)

            self.scheduler.step(val_loss)
            self.early_stopper(val_loss, self.model)

            end = time.time()
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['epoch_time'].append(end - start)

            self.writer.add_scalar("Train Loss", train_loss, epoch + 1)
            self.writer.add_scalar("Train Accuracy", train_acc, epoch + 1)
            self.writer.add_scalar("Validation Loss", val_loss, epoch + 1)
            self.writer.add_scalar("Validation Accuracy", val_acc, epoch + 1)

            print(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Time: {end - start:.4f}s")

            if self.early_stopper.early_stop:
                print(f"Early stopping at epoch {epoch}")
                break

        self.writer.close()
        return epoch + 1

    def test(self, testloader, num_classes):
        if self.early_stopper.best_model is not None:
            self.model.load_state_dict(self.early_stopper.best_model)

        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        precision, recall, f1, accuracy = compute_metrics(all_preds, all_labels, num_classes)

        print(f'Test Precision: {precision:.7f}')
        print(f'Test Recall: {recall:.7f}')
        print(f'Test F1: {f1:.7f}')
        print(f'Test Accuracy: {accuracy * 100:.4f}%')

        return precision, recall, f1, accuracy

    def save_confusion_matrix(self, testloader, class_names, save_path):
        self.model.load_state_dict(self.early_stopper.best_model)
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        save_confusion_matrix(all_labels, all_preds, class_names, save_path)
