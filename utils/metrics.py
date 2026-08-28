"""
评估指标计算和混淆矩阵可视化
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def compute_metrics(all_preds, all_labels, num_classes):
    """
    计算分类评估指标

    Args:
        all_preds: 预测标签列表
        all_labels: 真实标签列表
        num_classes: 类别数

    Returns:
        precision, recall, f1, accuracy
    """
    true_positives = np.zeros(num_classes)
    false_positives = np.zeros(num_classes)
    false_negatives = np.zeros(num_classes)

    for pred, label in zip(all_preds, all_labels):
        if pred == label:
            true_positives[label] += 1
        else:
            false_positives[pred] += 1
            false_negatives[label] += 1

    precisions = np.zeros(num_classes, dtype=np.float64)
    mask = (true_positives + false_positives) > 0
    precisions[mask] = true_positives[mask] / (true_positives[mask] + false_positives[mask])

    recalls = np.zeros(num_classes, dtype=np.float64)
    mask = (true_positives + false_negatives) > 0
    recalls[mask] = true_positives[mask] / (true_positives[mask] + false_negatives[mask])

    f1_scores = np.zeros(num_classes, dtype=np.float64)
    mask = (precisions + recalls) > 0
    f1_scores[mask] = 2 * (precisions[mask] * recalls[mask]) / (precisions[mask] + recalls[mask])

    accuracy = np.mean(np.asarray(all_preds) == np.asarray(all_labels)) if all_labels else 0.0
    return np.mean(precisions), np.mean(recalls), np.mean(f1_scores), accuracy


def save_confusion_matrix(all_labels, all_preds, class_names, save_path):
    """
    保存混淆矩阵可视化图

    Args:
        all_labels: 真实标签列表
        all_preds: 预测标签列表
        class_names: 类别名称列表
        save_path: 保存路径
    """
    cm = confusion_matrix(
        all_labels,
        all_preds,
        labels=list(range(len(class_names))),
    )
    plt.figure(figsize=(14, 14))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                annot_kws={"size": 20},
                cbar_kws={"shrink": 0.8})
    plt.xlabel('Predicted Label', fontsize=18)
    plt.ylabel('True Label', fontsize=18)
    plt.title('Confusion Matrix', fontsize=18)
    plt.xticks(fontsize=18, rotation=45, ha='right')
    plt.yticks(fontsize=18, rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
