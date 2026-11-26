"""Training loop with early stopping on the validation AUC."""

import copy
import time

import torch
import torch.nn.functional as F

from rasp.models.rasp import alignment_loss
from rasp.utils.metrics import evaluate


def train_one_epoch(model, data, optimizer, alpha, args):
    """Train one epoch and return the mean losses."""
    model.train()
    order = data.train_index[torch.randperm(len(data.train_index), device=data.train_index.device)]

    # Accumulate on the device and read once per epoch; calling .item() every batch stalls the GPU
    device = data.train_index.device
    total_loss = torch.zeros((), device=device)
    total_ce = torch.zeros((), device=device)
    total_align = torch.zeros((), device=device)
    total_rating = torch.zeros((), device=device)
    beta = args.rating_loss_weight
    batch_count = 0
    for start in range(0, len(order), args.batch_size):
        batch = order[start:start + args.batch_size]
        users = data.users[batch]
        items = data.items[batch]
        labels = data.labels[batch]

        # Training samples remove their own rating from the preference sums
        hidden = model.hidden(users, items, self_ratings=data.raw_ratings[batch])
        logits = model.classifier[-1](hidden)
        ce_loss = F.cross_entropy(logits, labels)
        loss = ce_loss

        align = torch.zeros((), device=logits.device)
        if alpha > 0:
            # Sample batch_size distinct items uniformly from all items: rare and popular items
            # are aligned equally often
            align_items = torch.randperm(data.num_items, device=items.device)[:args.batch_size]
            semantic = model.semantic_vectors(align_items)
            collaborative = model.collaborative_vectors(align_items)
            align = alignment_loss(semantic, collaborative, args.temperature)
            loss = loss + alpha * align

        rating_loss = torch.zeros((), device=logits.device)
        if beta > 0:
            rating_loss = F.mse_loss(model.rating_head(hidden).squeeze(1), data.ratings[batch])
            loss = loss + beta * rating_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.detach()
        total_ce += ce_loss.detach()
        total_align += align.detach()
        total_rating += rating_loss.detach()
        batch_count += 1

    return {
        "train_loss": total_loss.item() / batch_count,
        "train_ce": total_ce.item() / batch_count,
        "train_align": total_align.item() / batch_count,
        "train_rating": total_rating.item() / batch_count,
    }


def fit(model, data, optimizer, alpha, args):
    """Train until the validation AUC stops improving.

    Returns the state of the best epoch, its number, and one log row per epoch.
    """
    log_rows = []
    best_score = -1.0
    best_epoch = 0
    best_state = None
    for epoch in range(1, args.max_epochs + 1):
        start_time = time.time()
        losses = train_one_epoch(model, data, optimizer, alpha, args)
        valid_metrics = evaluate(model, data, data.valid_index)
        seconds = time.time() - start_time

        log_row = {"epoch": epoch}
        log_row.update(losses)
        for key, value in valid_metrics.items():
            log_row["valid_" + key] = value
        log_row["seconds"] = seconds
        log_rows.append(log_row)
        print(f"epoch {epoch}  loss {losses['train_loss']:.4f} (ce {losses['train_ce']:.4f}, "
              f"align {losses['train_align']:.4f})  valid AUC {valid_metrics['auc']:.4f}  {seconds:.1f}s", flush=True)

        if valid_metrics["auc"] > best_score:
            best_score = valid_metrics["auc"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= args.patience:
            print(f"No improvement in validation AUC for {args.patience} epochs, stopping.")
            break
    return best_state, best_epoch, log_rows
