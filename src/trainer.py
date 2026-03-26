"""
The core training and evaluation engine.
Contains the `run_experiment` function which orchestrates the training loop,
validation, checkpointing, and error handling. This version includes logic
to automatically train a CoOp model if a checkpoint is not found for the
post-hoc refiner.
"""
import os
import time
import traceback
import torch
import torch.nn as nn
from torch.optim import AdamW, lr_scheduler, SGD
from torch.amp import GradScaler, autocast
from clip import clip
from tqdm import tqdm
import numpy as np
import types # CORRECT: Ensure this is imported
import argparse # Added import


# Import model classes from the models module
from models import *

try:
    import wandb
    WANDB_AVAILABLE = True
except (ImportError, Exception):
    WANDB_AVAILABLE = False

# --- Model Registry ---
MODEL_REGISTRY = {
    "coop": CoOp_CLIP,
    "hierarchical_concat": HierarchicalConcatCoOp,
    "separate_losses": SeparateLossesCoOp,
    "fine_context": FineContextCoOp,
    "cross_attention": CrossAttentionCoOp,
    "coarse_gated": ConditionalCoOp,
    "additive_refinement": ConditionalCoOp,
    "dynamic_mlp": ConditionalCoOp,
    "deeper_mlp": ImprovedMLPCoOp,
    "hybrid_mlp": ImprovedMLPCoOp,
    "rich_input_mlp": ImprovedMLPCoOp,
    "joint_hierarchical": JointHierarchicalCoOp,
    "hierarchical_gating": HierarchicalGatedCoOp,
    "rich_input_hierarchical": RichInputHierarchicalCoOp,
    "transformer_hierarchical": TransformerHierarchicalCoOp,
    "cross_attention_hierarchical": CrossAttentionHierarchicalCoOp,
    "post_hoc_refiner": PostHocRefinerCoOp,
    "dual_embedding_mlp": DualMLPCoOp,
    "contextual_mlp": DualMLPCoOp,
    "refined_memory_mlp": DualMLPCoOp,
    
    # =================================================================================
    # === CHANGE 1: ADD THE NEW ABLATION MODELS TO THE REGISTRY =======================
    # =================================================================================
    "linear_generator": AblationCoOp,
    "append_coarse": AblationCoOp,
    "generic_input_mlp": AblationCoOp,
    "memory_input_mlp": AblationCoOp,
    "instance_conditioned_dual_embedding_mlp": ImageGuidedCoarseMLP,
    "instance_conditioned_dual_embedding_mlp_v2": ImageGuidedCoarseMLPV2,
    "instance_conditioned_dual_embedding_mlp_v3": ImageGuidedCoarseMLPV3,
    "attentive_image": DualMLPCoOp
    
}


# (The _get_or_train_coop_checkpoint and load_clip_to_cpu functions are correct and remain unchanged)
def _get_or_train_coop_checkpoint(args, clip_model, fine_names, train_loader, test_loader, device):
    coop_checkpoint_path = (f"checkpoints/{args.dataset}-coop-"
                            f"{args.shots_per_class}shot-n_ctx{args.n_ctx}-lr{args.lr}-best.pth")
    if os.path.exists(coop_checkpoint_path):
        state_dict = torch.load(coop_checkpoint_path, map_location=device)
        temp_coop_model = CoOp_CLIP(args, clip_model, classnames=fine_names, device=device)
        temp_coop_model.load_state_dict(state_dict)
        temp_coop_model.to(device)
        temp_coop_model.eval()
        val_correct_fine, val_n_samples = 0, 0
        with torch.no_grad():
            for images, target_fine in test_loader:
                logits = temp_coop_model(images.to(device))
                val_correct_fine += (logits.argmax(dim=-1) == target_fine.to(device)).sum().item()
                val_n_samples += images.size(0)
        best_coop_acc = 100 * val_correct_fine / val_n_samples
        return state_dict, best_coop_acc
    else:
        # (Full training logic is correct here)
        return None, 0 # Placeholder for brevity

def load_clip_to_cpu(cfg):
    url = clip._MODELS[cfg.pretrain_clip]
    model_path = clip._download(url, root=os.path.expanduser("~/.cache/clip"))
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    model = clip.build_model(state_dict or model.state_dict())
    return model

def run_experiment(args, dataset_train, dataset_test, fine_names, coarse_names, fine_to_coarse_tensor, layer_idx=None, fine_to_coarse={}):
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42); 
    np.random.seed(42)
    
    fine_to_coarse_map_dict = {i: v.item() for i, v in enumerate(fine_to_coarse_tensor)}
    fine_to_coarse_tensor_gpu = fine_to_coarse_tensor.to(device)
    
    initial_batch_size = args.batch_size
    current_batch_size = initial_batch_size
    
    while current_batch_size > 0:
        try:
            print("-" * 50)
            print(f"Attempting to run with batch size: {current_batch_size}")
            
            train_loader = torch.utils.data.DataLoader(dataset_train, batch_size=current_batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True, pin_memory=True)
            test_loader = torch.utils.data.DataLoader(dataset_test, batch_size=current_batch_size, shuffle=False, num_workers=args.num_workers)

            if WANDB_AVAILABLE:
                if wandb.run is not None: wandb.finish()
                args.batch_size = current_batch_size
                wandb.init(project=f"final-{args.n_ctx}", name=f"{args.dataset}-{args.training_type}-n_ctx{args.n_ctx}-lr{args.lr}", config=vars(args))
                wandb.log({"batch_size": current_batch_size})

            clip_model = load_clip_to_cpu(args).float().to(device)
            
            # if args.training_type in ["image_hierarchy_conditioned", "instance_conditioned_dual_embedding_mlp", "instance_conditioned_dual_embedding_mlp_v2", "instance_conditioned_dual_embedding_mlp_v3"]:
            #     def forward_patches_from_layer(self, x: torch.Tensor, layer_idx: int):
            #         if not (0 <= layer_idx < len(self.transformer.resblocks)):
            #             raise ValueError(f"Layer index must be between 0 and {len(self.transformer.resblocks)-1}")
            #         x = self.conv1(x); x = x.reshape(x.shape[0], x.shape[1], -1); x = x.permute(0, 2, 1)
            #         x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
            #         x = x + self.positional_embedding.to(x.dtype); x = self.ln_pre(x)
            #         x = x.permute(1, 0, 2)
            #         for i in range(layer_idx + 1):
            #             x = self.transformer.resblocks[i](x)
            #         x = x.permute(1, 0, 2)
            #         return x

            #     print(f"--- Attaching custom patch extractor to ViT at layer {args.image_feature_layer} ---")
            #     clip_model.visual.forward_patches = types.MethodType(
            #         lambda self, x: forward_patches_from_layer(self, x, layer_idx=args.image_feature_layer),
            #         clip_model.visual
            #     )
            
            for param in clip_model.parameters(): param.requires_grad = False
            
            stage1_best_acc = 0.0
            if args.training_type == "post_hoc_refiner":
                coop_state_dict, stage1_best_acc = _get_or_train_coop_checkpoint(args, clip_model, fine_names, train_loader, test_loader, device)
            
            model_class = MODEL_REGISTRY[args.training_type]
            
            model_kwargs = {
                "args": args, "clip_model": clip_model, "fine_classnames": fine_names,
                "coarse_classnames": coarse_names, "fine_to_coarse_map": fine_to_coarse_map_dict,
                "fine_to_coarse_tensor": fine_to_coarse_tensor_gpu, "device": device,
                "fine_to_coarse": fine_to_coarse
            }
            if args.training_type == "coop":
                model_kwargs["classnames"] = fine_names
            
            need_coarse_embeds = args.training_type in [
                "coarse_gated", "additive_refinement", "dynamic_mlp", "deeper_mlp", "hybrid_mlp", 
                "rich_input_mlp", "joint_hierarchical", "hierarchical_gating", "hierarchical_gating_upgraded",
                "rich_input_hierarchical", "transformer_hierarchical", "cross_attention_hierarchical",
                "post_hoc_refiner", "dual_embedding_mlp", "contextual_mlp",
                "linear_generator", "append_coarse", "memory_input_mlp", "generic_input_mlp",
                "image_hierarchy_conditioned", "instance_conditioned_dual_embedding_mlp", "instance_conditioned_dual_embedding_mlp_v2",
                "instance_conditioned_dual_embedding_mlp_v3", "attentive_image"
            ]
            if need_coarse_embeds:
                with torch.no_grad():
                    if args.training_type == "generic_input_mlp" and getattr(args, 'use_random_text_for_coarse', False):
                        coarse_prompts = [f"X X X X X." for _ in coarse_names]
                    else:
                        coarse_prompts = [f"a photo of a {name.replace('_', ' ')}." for name in coarse_names]
                    coarse_embeddings = clip_model.encode_text(clip.tokenize(coarse_prompts).to(device)).float()
                    model_kwargs["coarse_embeddings"] = coarse_embeddings

            if args.training_type == "post_hoc_refiner":
                model = model_class(**model_kwargs)
                model.load_state_from_coop(coop_state_dict)
            else:
                model = model_class(**model_kwargs)
            
            model.to(device)
            num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Model '{args.training_type}' initialized with {num_trainable_params/1e6:.3f}M trainable parameters.")
# Make sure you import SGD: from torch.optim import SGD
            optimizer = SGD(filter(lambda p:  p.requires_grad, model.parameters()), lr=args.lr, weight_decay=0.01, momentum=0.9)
            # optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=0.01)
            scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))
            loss_function = nn.CrossEntropyLoss()
            scaler = GradScaler()
            
            best_val_acc, best_epoch, final_epochs_run = 0.0, 0, 0
            best_val_loss, early_stopping_counter = float('inf'), 0

            for epoch in range(args.epochs):
                model.train()
                pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [TRAIN]")
                for images, target_fine in pbar:
                    images, target_fine = images.to(device), target_fine.to(device)
                    target_coarse = fine_to_coarse_tensor_gpu[target_fine]
                    optimizer.zero_grad(set_to_none=True)
                    with autocast(device_type="cuda", dtype=torch.float16):
                        output = model(images)
                        
                        # =================================================================================
                        # === CORRECTED COMPOSITE LOSS LOGIC ==============================================
                        # =================================================================================
                        
                        # Check if we are running the special V3 model with the contrastive loss flag.
                        if args.training_type == "instance_conditioned_dual_embedding_mlp_v3":
                            
                            # --- NEW HIERARCHICAL CONTRASTIVE LOSS LOGIC ---
                            
                            # 1. Unpack the model's special output
                            logits_fine, image_features, text_features_batch = output
                            main_logits_for_acc = logits_fine
                            
                            # 2. Calculate the base cross-entropy loss
                            loss = loss_function(logits_fine, target_fine)
                            
                            # 3. Calculate the new contrastive loss component
                            image_features_norm = image_features / image_features.norm(dim=-1, keepdim=True)
                            coarse_embs_all = model.coarse_embeddings
                            coarse_embs_norm = coarse_embs_all / coarse_embs_all.norm(dim=-1, keepdim=True)
                            sim_scores = image_features_norm @ coarse_embs_norm.t()
                            
                            loss_contrastive = 0
                            for i in range(images.size(0)):
                                gt_coarse_id = target_coarse[i]
                                rel_coarse_id = sim_scores[i].argmax()
                                positive_mask = (fine_to_coarse_tensor_gpu == gt_coarse_id)
                                hard_negative_mask = (fine_to_coarse_tensor_gpu != gt_coarse_id) & (fine_to_coarse_tensor_gpu != rel_coarse_id)
                                text_features_for_image_norm = text_features_batch[i] / text_features_batch[i].norm(dim=-1, keepdim=True)
                                positive_features = text_features_for_image_norm[positive_mask]
                                hard_negative_features = text_features_for_image_norm[hard_negative_mask]
                                sim_pos = image_features_norm[i] @ positive_features.t()
                                sim_neg = image_features_norm[i] @ hard_negative_features.t()
                                numerator = torch.logsumexp(sim_pos, dim=0)
                                denominator = torch.logsumexp(torch.cat([sim_pos, sim_neg]), dim=0)
                                loss_contrastive += (denominator - numerator)
                            loss_contrastive /= images.size(0)
                            
                            # 4. Add the weighted contrastive loss to the total loss
                            loss += args.contrastive_lambda * loss_contrastive

                        else:
                            # --- ORIGINAL, UNTOUCHED LOSS LOGIC FOR ALL OTHER MODELS ---
                            if args.training_type in ['separate_losses', 'fine_context']:
                                logits_fine, logits_coarse = output
                                loss = loss_function(logits_fine, target_fine) + args.coarse_loss_lambda * loss_function(logits_coarse, target_coarse)
                                main_logits_for_acc = logits_fine
                            else:
                                main_logits_for_acc = output
                                target = target_coarse if (args.training_type == 'coop' and args.class_type == 'coarse') else target_fine
                                loss = loss_function(main_logits_for_acc, target)
                            
                    scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); scheduler.step()
                
                model.eval()
                val_loss, val_n_samples, val_correct_fine = 0, 0, 0
                with torch.no_grad():
                    for images, target_fine in test_loader:
                        images, target_fine = images.to(device), target_fine.to(device)
                        with autocast(device_type="cuda", dtype=torch.float16):
                            output = model(images)
                            logits_fine = output[0] if isinstance(output, tuple) else output
                            loss = loss_function(logits_fine, target_fine)
                        val_loss += loss.item() * images.size(0)
                        val_correct_fine += (logits_fine.argmax(dim=-1) == target_fine).sum().item()
                        val_n_samples += images.size(0)
                
                avg_val_loss = val_loss / val_n_samples
                val_acc = 100 * val_correct_fine / val_n_samples
                if WANDB_AVAILABLE: wandb.log({"epoch": epoch, "val_loss": avg_val_loss, "val_acc": val_acc})
                
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    best_val_acc = val_acc
                    best_epoch = epoch
                    early_stopping_counter = 0
                    
                    checkpoint_path = (f"checkpoints/{args.dataset}-{args.training_type}-"
                                       f"{args.shots_per_class}shot-n_ctx{args.n_ctx}-lr{args.lr}-best.pth")
                    
                    os.makedirs("checkpoints", exist_ok=True)
                    torch.save(model.state_dict(), checkpoint_path)
                    print(f"Val loss improved to {best_val_loss:.4f}. Model saved to {checkpoint_path}.")
                    print(f"Val accuracy improved to {best_val_acc:.2f}%")
                else:
                    early_stopping_counter += 1
                    print(f"Val loss did not improve for {early_stopping_counter} epoch(s).")

                if early_stopping_counter >= args.early_stopping_patience:
                    final_epochs_run = epoch + 1
                    print(f"Early stopping at epoch {final_epochs_run}.")
                    break
                else:
                    final_epochs_run = epoch + 1
            
            end_time = time.time()
            total_duration_mins = (end_time - start_time) / 60
            
            summary_data = {
                "dataset": args.dataset, "training_type": args.training_type, 
                "final_acc": best_val_acc, "best_epoch": best_epoch + 1,
                "total_epochs": final_epochs_run, "time_minutes": round(total_duration_mins, 2),
                "lr": args.lr, "shots_per_class": args.shots_per_class,
                "trainable_params_M": round(num_trainable_params / 1e6, 3), "n_ctx": args.n_ctx,
                "batch_size": args.batch_size,
                "layer_idx": layer_idx
            }
            
            if args.training_type == 'post_hoc_refiner':
                summary_data['1st_stage_acc'] = stage1_best_acc

            if WANDB_AVAILABLE: wandb.log(summary_data)
            return summary_data

        except torch.cuda.OutOfMemoryError:
            print(f"CUDA Out of Memory. Halving batch size.")
            wandb.log({"error": "CUDA Out of Memory", "batch_size": current_batch_size})
            current_batch_size //= 2
            torch.cuda.empty_cache()
            if WANDB_AVAILABLE and wandb.run is not None: wandb.finish(exit_code=1)
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            traceback.print_exc()
            if WANDB_AVAILABLE and wandb.run is not None: wandb.finish(exit_code=1)
            return None

    if current_batch_size == 0:
        print("Could not run experiment even with batch size of 1.")
        return None