# -*- coding: utf-8 -*-
from torch.utils.data import DataLoader
import tqdm
from torch.cuda.amp import GradScaler, autocast
import torch.nn.functional as F
from torch import nn
import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import datetime
import os
import json
try:
    from .metrics import get_roc_metrics, get_precision_recall_metrics
except ImportError:
    from metrics import get_roc_metrics, get_precision_recall_metrics

from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.optim import AdamW
import time

def evaluate_model_SPO(model, data, DEVICE):
    model.to(DEVICE)
    model.eval()
    loss = 0
    eval_loader = DataLoader(data, batch_size=1, shuffle=False)
    epoch_crit_train_original, epoch_crit_train_sampled = [],[]
    start_time = time.time()
    with torch.no_grad():
        for batch in tqdm.tqdm(eval_loader, desc="Evaluating"):
            text = batch
            output = model(text)
            loss += output['loss'].item()
            
            # Safely extract crit values
            original_crit = output['crit'][1]
            sampled_crit = output['crit'][3]
            
            # Ensure tensor format and convert to list
            if isinstance(original_crit, torch.Tensor):
                if original_crit.numel() == 1:
                    epoch_crit_train_original.extend([original_crit.item()])
                else:
                    epoch_crit_train_original.extend(original_crit.tolist())
            else:
                epoch_crit_train_original.extend([float(original_crit)])
                
            if isinstance(sampled_crit, torch.Tensor):
                if sampled_crit.numel() == 1:
                    epoch_crit_train_sampled.extend([sampled_crit.item()])
                else:
                    epoch_crit_train_sampled.extend(sampled_crit.tolist())
            else:
                epoch_crit_train_sampled.extend([float(sampled_crit)])
            
        print(f"Total time: {time.time() - start_time:.4f}s")
        avg_loss = loss / len(eval_loader)
        fpr, tpr, roc_auc = get_roc_metrics(epoch_crit_train_original, epoch_crit_train_sampled)
        p, r, pr_auc = get_precision_recall_metrics(epoch_crit_train_original, epoch_crit_train_sampled)
    
    print(f"val_loss: {avg_loss:.6f}")
    print(f"val_ROC_AUC: {roc_auc:.4f}, PR AUC: {pr_auc:.4f}")
    print(f"val_Real_mean/std: {np.mean(epoch_crit_train_original):.2f}/{np.std(epoch_crit_train_original):.2f}, val_Samples_mean/std: {np.mean(epoch_crit_train_sampled):.2f}/{np.std(epoch_crit_train_sampled):.2f}")
    print("="*10)
    
    results_dict = {
        "name": "SPO",
        'val_loss': avg_loss,
        'val_ROC_AUC': roc_auc,
        'val_PR_AUC': pr_auc,
        'val_crit_real_mean': np.mean(epoch_crit_train_original),
        'val_crit_real_std': np.std(epoch_crit_train_original),
        'val_crit_sampled_mean': np.mean(epoch_crit_train_sampled),
        'val_crit_sampled_std': np.std(epoch_crit_train_sampled),
        'crit_real': epoch_crit_train_original,
        'crit_sampled': epoch_crit_train_sampled,
        'fpr': fpr,
        'tpr': tpr,
    }
    return results_dict


def fine_tune_ours(model, data, DEVICE, ckpt_dir='./ckpt', args=None):
    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    writer = SummaryWriter(log_dir=f"logs/{args.task_name}_spo_lr_{args.lr}_beta_{args.beta}_a_{args.a}_{current_time}/train_ai_detection")

    is_paper = getattr(args, 'impl', 'legacy') == 'paper'
    train_loader = DataLoader(data[0], batch_size=1, shuffle=True)
    epochs = args.epochs
    style_lr = getattr(args, 'style_lr', None)
    if is_paper and style_lr is not None:
        style_params = [p for n, p in model.named_parameters() if p.requires_grad and '.style.' in n]
        other_params = [p for n, p in model.named_parameters() if p.requires_grad and '.style.' not in n]
        param_groups = []
        if style_params:
            param_groups.append({'params': style_params, 'lr': style_lr})
        if other_params:
            param_groups.append({'params': other_params, 'lr': args.lr})
        optimizer = AdamW(param_groups)
        trainable_params = style_params + other_params
    else:
        trainable_params = [p for p in model.parameters() if p.requires_grad] if is_paper else model.parameters()
        optimizer = AdamW(trainable_params, lr=args.lr)
    accumulation_steps = args.a
    total_steps = (len(train_loader) * epochs) // accumulation_steps if is_paper else len(train_loader) * epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=0,
                                  last_epoch=-1)

    scaler = GradScaler()
    model.to(DEVICE)

    epoch_losses, i, loss = [], 0, torch.tensor(0.0).to(DEVICE)
    epoch_crit_train_original, epoch_crit_train_sampled = [],[]
    start_time = time.time()
    for epoch in range(epochs):
        if is_paper or getattr(args, 'fix_train_mode', False):
            model.train()
        print(f"[train] epoch {epoch} model.training={model.training}")
        optimizer.zero_grad()
        epoch_losses = []
        start_time = time.time()
        for batch in tqdm.tqdm(train_loader, desc=f"Fine-tuning: {epoch} epoch"):
            text = batch
            if not is_paper:
                scheduler.step()
            with autocast():
                outputs_1 = model(text)
                epoch_crit_train_original.extend(outputs_1['crit'][1].tolist())
                epoch_crit_train_sampled.extend(outputs_1['crit'][3].tolist())
                loss += (outputs_1['loss'].to(torch.float32)) / accumulation_steps
            
            
            if ((i + 1) % accumulation_steps) == 0:
                scaler.scale(loss).backward()
                if is_paper:
                    scaler.unscale_(optimizer)
                    max_grad_norm = getattr(args, 'max_grad_norm', 1.0)
                    if max_grad_norm > 0:
                        # Clip style LoRA, content LoRA, and HCM head independently
                        style_params = [p for n, p in model.named_parameters() if p.requires_grad and '.style.' in n]
                        content_lora_params = [p for n, p in model.named_parameters() if p.requires_grad and '.content.' in n]
                        head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith('hcm.')]
                        for group in (style_params, content_lora_params, head_params):
                            if group:
                                torch.nn.utils.clip_grad_norm_(group, max_grad_norm)
                scaler.step(optimizer)
                optimizer.zero_grad()
                scaler.update()
                if is_paper:
                    scheduler.step()
                writer.add_scalar('Loss/train', loss.item(), i)  
                epoch_losses.append(loss.item())
                loss = torch.tensor(0.0).to(DEVICE)
            if not is_paper:
                epoch_losses.append(loss.item())
            i += 1
        print(f"Total time: {time.time() - start_time:.4f}s") 
        fpr, tpr, roc_auc = get_roc_metrics(epoch_crit_train_original, epoch_crit_train_sampled)
        p, r, pr_auc = get_precision_recall_metrics(epoch_crit_train_original, epoch_crit_train_sampled)
        
        print(f"ROC AUC: {roc_auc:.4f}, PR AUC: {pr_auc:.4f}")
        print(f"Real mean/std: {np.mean(epoch_crit_train_original):.2f}/{np.std(epoch_crit_train_original):.2f}, Samples mean/std: {np.mean(epoch_crit_train_sampled):.2f}/{np.std(epoch_crit_train_sampled):.2f}")
        epoch_avg_loss = np.mean(epoch_losses)
        
        writer.add_scalar('Loss/epoch', epoch_avg_loss, epoch)
        writer.add_scalar('ROC_AUC/epoch', roc_auc, epoch)
        writer.add_scalar('PR_AUC/epoch', pr_auc, epoch)
        writer.add_scalar('Real_mean/epoch',np.mean(epoch_crit_train_original),epoch)
        writer.add_scalar('Real_std/epoch',np.std(epoch_crit_train_original),epoch)
        writer.add_scalar('Sampled_mean/epoch',np.mean(epoch_crit_train_sampled),epoch)
        writer.add_scalar('Sampled_std/epoch',np.std(epoch_crit_train_sampled),epoch)
        epoch_crit_train_original, epoch_crit_train_sampled = [],[] # reset crit
        print(f"\nAverage Loss for Epoch {epoch}: {epoch_avg_loss}")
        
        if ((epoch+1) % args.val_freq)==0: # eval and save model every val_freq epoch
            
            dataset_name = args.eval_dataset.split("/")[-1].split("_")[0]
            print(f"Evaluating on {dataset_name}...")
            val_result = evaluate_model_SPO(model, data[1], DEVICE)
            valwriter = SummaryWriter(log_dir=f"logs/{args.task_name}_spo_lr_{args.lr}_beta_{args.beta}_a_{args.a}_{current_time}/val_{dataset_name}")
            valwriter.add_scalar('val_Loss/epoch', val_result['val_loss'], epoch)
            valwriter.add_scalar('val_ROC_AUC/epoch', val_result['val_ROC_AUC'], epoch)
            valwriter.add_scalar('val_PR_AUC/epoch', val_result['val_PR_AUC'], epoch)
            valwriter.add_scalar('val_Real_mean/epoch', val_result['val_crit_real_mean'], epoch)
            valwriter.add_scalar('val_Real_std/epoch', val_result['val_crit_real_std'], epoch)
            valwriter.add_scalar('val_Sampled_mean/epoch', val_result['val_crit_sampled_mean'], epoch)
            valwriter.add_scalar('val_Sampled_std/epoch', val_result['val_crit_sampled_std'], epoch)
            valwriter.close()
            
    # Collect style-branch score statistics for normalization before saving
    if hasattr(model, 'update_spo_statistics'):
        print("Collecting style-branch score statistics for normalization...")
        
        # Run a pass over the training set to collect raw curvature scores
        model.eval()
        train_human_scores = []
        train_ai_scores = []
        
        with torch.no_grad():
            eval_loader = DataLoader(data[0], batch_size=1, shuffle=False)  # Use training set
            for batch in eval_loader:
                text = batch
                
                # Temporarily disable multiscale branch to obtain raw style scores
                original_use_multiscale = model.use_multiscale
                if hasattr(model, 'use_multiscale'):
                    model.use_multiscale = False
                
                output = model(text)
                
                # Restore original setting
                if hasattr(model, 'use_multiscale'):
                    model.use_multiscale = original_use_multiscale
                
                # Collect unnormalized raw style curvature scores
                if hasattr(model, 'spo_stats_collected') and not model.spo_stats_collected:
                    # Collect raw scores before normalization statistics are fitted
                    human_crit = output['crit'][1]  # train_original_crit
                    ai_crit = output['crit'][3]     # train_sampled_crit
                    
                    # Safely extract scalar values
                    if isinstance(human_crit, torch.Tensor):
                        if human_crit.numel() == 1:
                            human_score = human_crit.item()
                        else:
                            human_score = human_crit.cpu().numpy().flatten()[0]
                    else:
                        human_score = float(human_crit)
                        
                    if isinstance(ai_crit, torch.Tensor):
                        if ai_crit.numel() == 1:
                            ai_score = ai_crit.item()
                        else:
                            ai_score = ai_crit.cpu().numpy().flatten()[0]
                    else:
                        ai_score = float(ai_crit)
                    
                    train_human_scores.append(human_score)
                    train_ai_scores.append(ai_score)
        
        # Fit normalization statistics
        if train_human_scores and train_ai_scores:
            model.update_spo_statistics(train_human_scores, train_ai_scores)
    
    if not os.path.exists(ckpt_dir):
        os.makedirs(ckpt_dir)
    model.save_pretrained(ckpt_dir)
    print(f"Saved finetuned model to {os.path.join(ckpt_dir, 'model.bin')}")
    
    writer.close()
    return model


def run(
    model, 
    data, 
    DEVICE,
    args,
    ckpt_dir='./ckpt',
    ):
    
    if args.ebt or args.eval_only:
        print("Evaluating model before tuning...")
        dataset_name = args.eval_dataset.split("/")[-1].split("_")[0]
        d = evaluate_model_SPO(model, data[1], DEVICE)
        if args.SPOtrained:
            output_path = os.path.join(args.output_file, f"{dataset_name}.spo.json" )
        else:
            method_name=args.base_model.split("_")[-1]
            output_path = os.path.join(args.output_file, f"{dataset_name}.{method_name}.json" )
        with open(output_path, "w") as j:
            json.dump(d,j)
        print(f"Results saved to {output_path}.")
    if args.eval_only:
        return

    print('Fine-tuning model...')
    model = fine_tune_ours(
        model, 
        data,
        DEVICE=DEVICE, 
        ckpt_dir=ckpt_dir,
        args=args
    )
    



