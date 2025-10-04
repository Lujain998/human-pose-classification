

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report

@torch.no_grad()
def _move_to_device(batch, device):
    if isinstance(batch, (list, tuple)):
        return tuple(_move_to_device(x, device) for x in batch)
    return batch.to(device)

def train_epoch(model, loader, optimizer, criterion, max_grad_norm=1.0):
    """
    One full training epoch.
    - Applies gradient clipping if max_grad_norm > 0.
    - Returns average loss over the epoch.
    """
    model.train()
    total_loss = 0.0
    device = next(model.parameters()).device

    for Xb, yb in loader:
        Xb = Xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(Xb)
        loss = criterion(logits, yb)
        loss.backward()

        if max_grad_norm and max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        optimizer.step()
        total_loss += float(loss.item())

    return total_loss / max(1, len(loader))


def eval_epoch(model, loader, criterion, return_report=True):
    """
    Evaluation loop.
    - Does not update gradients.
    - Returns (avg_loss, accuracy, macro_f1, report_string or None).
    """
    model.eval()
    device = next(model.parameters()).device

    losses = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for Xb, yb in loader:
            Xb = Xb.to(device)
            yb = yb.to(device)

            logits = model(Xb)
            loss = criterion(logits, yb)
            losses.append(float(loss.item()))

            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(yb.cpu().numpy())

    all_preds = np.concatenate(all_preds) if all_preds else np.array([])
    all_labels = np.concatenate(all_labels) if all_labels else np.array([])

    avg_loss = np.mean(losses) if losses else 0.0
    acc = accuracy_score(all_labels, all_preds) if all_labels.size else 0.0
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0) if all_labels.size else 0.0
    report = classification_report(all_labels, all_preds, zero_division=0) if (return_report and all_labels.size) else None

    return avg_loss, acc, macro_f1, report
