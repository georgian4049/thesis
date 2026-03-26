# models.py
"""
Contains all PyTorch model definitions, including the various PromptLearner architectures
and their corresponding CoOp-style wrappers. This file is structured to separate the
logic for prompt generation (the "Learners") from the logic of the full CLIP-based
models that use them.
"""
import numpy as np
import torch
import torch.nn as nn
from clip import clip
import torch.nn.functional as F
# ==============================================================================
# === CORE COMPONENTS ==========================================================
# ==============================================================================

class TextEncoder(nn.Module):
    """
    A lightweight wrapper for the CLIP text encoder. It takes pre-computed prompt
    embeddings and passes them through the transformer and final layers of CLIP.
    """
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        """
        Forward pass for the text encoder.

        Args:
            prompts (torch.Tensor): The full prompt embeddings, including the learnable context.
            tokenized_prompts (torch.Tensor): The tokenized prompts, used to find the
                                              end-of-sequence token for feature extraction.
        """
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, ctx_dim]
        # take features from the eot token (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection
        return x

# ==============================================================================
# === STANDARD PROMPT LEARNER (COOP) ===========================================
# ==============================================================================

class PromptLearner(nn.Module):
    """
    The standard prompt learner from CoOp. It learns a single context vector that is
    prepended to each class name.
    """
    def __init__(self, args, classnames, clip_model, device):
        super().__init__()
        n_cls = len(classnames)
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        n_ctx = args.n_ctx

        # Initialize the learnable context vectors
        if args.ctx_init:
            # Use a pre-defined text prompt for initialization
            ctx_init = args.ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init).to(device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init
            print(f"Initializing standard context with text: '{prompt_prefix}'")
        else:
            # Use random initialization
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)
            print(f"Initializing standard context with {n_ctx} random vectors.")

        self.ctx = nn.Parameter(ctx_vectors)  # The learnable context

        # Create the full prompt template and tokenize it to get static parts
        classnames = [name.replace("_", " ") for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]
        
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        # Register the static parts of the prompt as buffers
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS token
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # Class name and EOS token
        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts

    def forward(self):
        """Assemble the final prompt embeddings."""
        ctx = self.ctx.unsqueeze(0).expand(self.n_cls, -1, -1)
        return torch.cat([self.token_prefix, ctx, self.token_suffix], dim=1)

# ==============================================================================
# === HIERARCHICAL PROMPT LEARNERS =============================================
# ==============================================================================

class HierarchicalPromptLearner(nn.Module):
    """
    A base class for prompt learners that use separate contexts for fine and coarse classes.
    This class correctly handles the initialization logic for both contexts.
    """
    def __init__(self, args, fine_classnames, coarse_classnames, clip_model, device, is_separate_model=False):
        super().__init__()
        self.n_fine_cls = len(fine_classnames)
        self.n_coarse_cls = len(coarse_classnames)
        self.dtype = clip_model.dtype
        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        self.device = device

        # --- Define and initialize Fine-Grained context ---
        if args.ctx_init:
            # Initialize from a given text prompt (e.g., "a_photo_of_a")
            self.fine_prefix_text = args.ctx_init.replace("_", " ")
            self.n_fine_ctx = len(self.fine_prefix_text.split(" "))
            prompt = clip.tokenize(self.fine_prefix_text).to(device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(self.dtype)
            fine_ctx_vectors = embedding[0, 1 : 1 + self.n_fine_ctx, :]
            print(f"Initializing fine-grained context with text: '{self.fine_prefix_text}'")
        else:
            # Initialize with random vectors
            self.n_fine_ctx = args.n_ctx
            self.fine_prefix_text = " ".join(["X"] * self.n_fine_ctx)
            fine_ctx_vectors = torch.empty(self.n_fine_ctx, self.ctx_dim, dtype=self.dtype)
            nn.init.normal_(fine_ctx_vectors, std=0.02)
            print(f"Initializing fine-grained context with {self.n_fine_ctx} random vectors.")
        self.fine_ctx = nn.Parameter(fine_ctx_vectors)

        # --- Define and initialize Coarse-Grained context ---
        
        # FIX 1: Safely access args.coarse_ctx to prevent AttributeError.
        # The original code crashed if args.coarse_ctx was not defined. We use getattr()
        # to safely retrieve it, providing None as a default if it's missing.
        coarse_ctx_attr = getattr(args, 'coarse_ctx', None)
        
        if is_separate_model:
            # For 'separate_losses', the coarse prompt should be independent, like the fine one.
            coarse_prefix_def = args.ctx_init if args.ctx_init else ""
        else:
            # For concatenation models, use the specific coarse context if provided,
            # otherwise default to a sensible joining phrase like ", a type of".
            coarse_prefix_def = coarse_ctx_attr if coarse_ctx_attr else ", a type of"

        if coarse_prefix_def:
            self.coarse_prefix_text = coarse_prefix_def.replace("_", " ")
            self.n_coarse_ctx = len(self.coarse_prefix_text.split(" "))
            prompt = clip.tokenize(self.coarse_prefix_text).to(device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(self.dtype)
            coarse_ctx_vectors = embedding[0, 1 : 1 + self.n_coarse_ctx, :]
            print(f"Initializing coarse-grained context with text: '{self.coarse_prefix_text}'")
        else:
            self.n_coarse_ctx = args.n_ctx
            self.coarse_prefix_text = " ".join(["X"] * self.n_coarse_ctx)
            coarse_ctx_vectors = torch.empty(self.n_coarse_ctx, self.ctx_dim, dtype=self.dtype)
            nn.init.normal_(coarse_ctx_vectors, std=0.02)
            print(f"Initializing coarse-grained context with {self.n_coarse_ctx} random vectors.")
        self.coarse_ctx = nn.Parameter(coarse_ctx_vectors)


class HierarchicalConcatPromptLearner(HierarchicalPromptLearner):
    """
    Builds a single, concatenated prompt: "[fine_prefix] [fine_class] [coarse_prefix] [coarse_class]."
    """
    def __init__(self, args, fine_classnames, coarse_classnames, fine_to_coarse_map, clip_model, device):
        super().__init__(args, fine_classnames, coarse_classnames, clip_model, device, is_separate_model=False)
        
        fine_classnames_proc = [name.replace("_", " ") for name in fine_classnames]
        coarse_classnames_proc = [name.replace("_", " ") for name in coarse_classnames]

        prompts = [
            f"{self.fine_prefix_text} {f_name} {self.coarse_prefix_text} {coarse_classnames_proc[fine_to_coarse_map[f_idx]]}."
            for f_idx, f_name in enumerate(fine_classnames_proc)
        ]

        self.tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(self.tokenized_prompts).type(self.dtype)
        
        # Calculate start and end indices for slicing the embeddings
        fine_name_start_idx = 1 + self.n_fine_ctx
        coarse_ctx_start_idx = fine_name_start_idx + 1 # Assuming fine class name is 1 token for slicing logic
        coarse_name_start_idx = coarse_ctx_start_idx + self.n_coarse_ctx

        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_middle", embedding[:, fine_name_start_idx:coarse_ctx_start_idx, :])
        self.register_buffer("token_suffix", embedding[:, coarse_name_start_idx:, :])

    def forward(self):
        """Assembles the final prompt by inserting the two learnable contexts."""
        fine_ctx = self.fine_ctx.unsqueeze(0).expand(self.n_fine_cls, -1, -1)
        coarse_ctx = self.coarse_ctx.unsqueeze(0).expand(self.n_fine_cls, -1, -1)
        
        # This reconstruction is more robust than the previous slicing logic
        # Note: This assumes class names are single tokens, which is a limitation of this specific model design.
        return torch.cat([
            self.token_prefix,
            fine_ctx,
            self.token_middle,
            coarse_ctx,
            self.token_suffix
        ], dim=1)


class FineCoarseSeparatePromptLearner(HierarchicalPromptLearner):
    """
    Builds two separate sets of prompts for fine and coarse classes, each with its own context.
    """
    def __init__(self, args, fine_classnames, coarse_classnames, clip_model, device):
        super().__init__(args, fine_classnames, coarse_classnames, clip_model, device, is_separate_model=True)
        
        fine_prompts = [self.fine_prefix_text + " " + name.replace("_", " ") + "." for name in fine_classnames]
        self.tokenized_fine_prompts = torch.cat([clip.tokenize(p) for p in fine_prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(self.tokenized_fine_prompts).type(self.dtype)
        self.register_buffer("token_prefix_fine", embedding[:, :1, :])
        self.register_buffer("token_suffix_fine", embedding[:, 1 + self.n_fine_ctx:, :])

        coarse_prompts = [self.coarse_prefix_text + " " + name.replace("_", " ") + "." for name in coarse_classnames]
        self.tokenized_coarse_prompts = torch.cat([clip.tokenize(p) for p in coarse_prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(self.tokenized_coarse_prompts).type(self.dtype)
        self.register_buffer("token_prefix_coarse", embedding[:, :1, :])
        self.register_buffer("token_suffix_coarse", embedding[:, 1 + self.n_coarse_ctx:, :])
        
    def forward(self):
        fine_ctx_expanded = self.fine_ctx.unsqueeze(0).expand(self.n_fine_cls, -1, -1)
        fine_prompts = torch.cat([self.token_prefix_fine, fine_ctx_expanded, self.token_suffix_fine], dim=1)
        
        coarse_ctx_expanded = self.coarse_ctx.unsqueeze(0).expand(self.n_coarse_cls, -1, -1)
        coarse_prompts = torch.cat([self.token_prefix_coarse, coarse_ctx_expanded, self.token_suffix_coarse], dim=1)
        
        return fine_prompts, coarse_prompts


# ==============================================================================
# === HIERARCHICAL MODELS WITH CROSS-ATTENTION =================================
# ==============================================================================

class CrossAttentionPromptLearner(HierarchicalConcatPromptLearner):
    """
    A prompt learner that refines the fine-grained context using cross-attention
    with the coarse-grained context, then builds a concatenated prompt.
    """
    def __init__(self, args, fine_classnames, coarse_classnames, fine_to_coarse_map, clip_model, device):
        super().__init__(args, fine_classnames, coarse_classnames, fine_to_coarse_map, clip_model, device)
        self.cross_attn = nn.MultiheadAttention(embed_dim=self.ctx_dim, num_heads=1, batch_first=True, dtype=self.dtype)

    def forward(self):
        # Refine fine_ctx by using it as a query to the coarse_ctx
        q = self.fine_ctx.unsqueeze(0)
        k = v = self.coarse_ctx.unsqueeze(0)
        refined_fine_ctx, _ = self.cross_attn(q, k, v)
        
        fine_ctx_expanded = refined_fine_ctx.squeeze(0).unsqueeze(0).expand(self.n_fine_cls, -1, -1)
        coarse_ctx_expanded = self.coarse_ctx.unsqueeze(0).expand(self.n_fine_cls, -1, -1)
        
        return torch.cat([
            self.token_prefix,
            fine_ctx_expanded,
            self.token_middle,
            coarse_ctx_expanded,
            self.token_suffix
        ], dim=1)


# ==============================================================================
# === BASE CLASSES FOR CONDITIONAL MODELS ======================================
# ==============================================================================

class BaseConditionalPromptLearner(nn.Module):
    """Base class for models that generate prompts conditioned on other information."""
    def __init__(self, args, fine_classnames, clip_model, device):
        super().__init__()
        self.n_ctx = args.n_ctx
        self.ctx_init = args.ctx_init.replace("_", " ") if args.ctx_init else ""
        if self.ctx_init:
            self.n_ctx = len(self.ctx_init.split(" "))
        
        dtype = clip_model.dtype
        fine_classnames_proc = [name.replace("_", " ") for name in fine_classnames]
        prompt_prefix = self.ctx_init if self.ctx_init else " ".join(["X"] * self.n_ctx)
        
        prompts = [prompt_prefix + " " + name + "." for name in fine_classnames_proc]
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)
        
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + self.n_ctx:, :])
        
        self.n_fine_cls = len(fine_classnames)
        self.tokenized_fine_prompts = tokenized_prompts

# ==============================================================================
# === CONDITIONAL PROMPT LEARNERS (GATED, MLP-BASED, ETC.) =====================
# ==============================================================================

class CoarseGatedPromptLearner(BaseConditionalPromptLearner):
    def __init__(self, args, fine_classnames, n_coarse_cls, clip_model, device):
        super().__init__(args, fine_classnames, clip_model, device)
        ctx_dim, dtype = clip_model.ln_final.weight.shape[0], clip_model.dtype
        print(f"Initializing Coarse-Gated Prompts: {n_coarse_cls} sets of {self.n_ctx} tokens.")
        if self.ctx_init:
            prompt = clip.tokenize(self.ctx_init).to(device)
            with torch.no_grad(): embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + self.n_ctx, :]
            self.coarse_prompts = nn.Parameter(ctx_vectors.repeat(n_coarse_cls, 1, 1))
        else:
            ctx_vectors = torch.empty(n_coarse_cls, self.n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            self.coarse_prompts = nn.Parameter(ctx_vectors)
    def forward(self, fine_to_coarse_map):
        return torch.cat([self.token_prefix, self.coarse_prompts[fine_to_coarse_map], self.token_suffix], dim=1)

class MLPConditionedPromptLearner(BaseConditionalPromptLearner):
    def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device):
        super().__init__(args, fine_classnames, clip_model, device)
        ctx_dim = clip_model.ln_final.weight.shape[0]
        print("Initializing Dynamic MLP Prompt Generator.")
        self.coarse_embeddings = coarse_embeddings.to(device)
        self.mlp = nn.Sequential(nn.Linear(ctx_dim, ctx_dim // 16), nn.ReLU(), nn.Linear(ctx_dim // 16, self.n_ctx * ctx_dim))
    def forward(self, fine_to_coarse_map):
        prompts = self.mlp(self.coarse_embeddings[fine_to_coarse_map]).view(self.n_fine_cls, self.n_ctx, -1)
        return torch.cat([self.token_prefix, prompts, self.token_suffix], dim=1)

class AdditiveRefinementPromptLearner(BaseConditionalPromptLearner):
    def __init__(self, args, fine_classnames, n_coarse_cls, clip_model, device):
        super().__init__(args, fine_classnames, clip_model, device)
        ctx_dim, dtype = clip_model.ln_final.weight.shape[0], clip_model.dtype
        print("Initializing Additive Refinement Prompts.")
        if self.ctx_init:
            prompt = clip.tokenize(self.ctx_init).to(device)
            with torch.no_grad(): embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + self.n_ctx, :]
        else:
            ctx_vectors = torch.empty(self.n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
        self.base_prompt = nn.Parameter(ctx_vectors)
        self.coarse_offsets = nn.Embedding(n_coarse_cls, self.n_ctx * ctx_dim)
    def forward(self, fine_to_coarse_map):
        base = self.base_prompt.expand(self.n_fine_cls, -1, -1)
        offsets = self.coarse_offsets(fine_to_coarse_map).view(self.n_fine_cls, self.n_ctx, -1)
        prompts = base + offsets
        return torch.cat([self.token_prefix, prompts, self.token_suffix], dim=1)

class DeeperMLPPromptLearner(BaseConditionalPromptLearner):
    def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device):
        super().__init__(args, fine_classnames, clip_model, device)
        ctx_dim = clip_model.ln_final.weight.shape[0]
        print("Initializing Deeper MLP Prompt Generator.")
        self.coarse_embeddings = coarse_embeddings.to(device)
        hidden_dim = ctx_dim // 4
        self.mlp = nn.Sequential(
            nn.Linear(ctx_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(hidden_dim, self.n_ctx * ctx_dim)
        )
    def forward(self, fine_to_coarse_map):
        prompts = self.mlp(self.coarse_embeddings[fine_to_coarse_map]).view(self.n_fine_cls, self.n_ctx, -1)
        return torch.cat([self.token_prefix, prompts, self.token_suffix], dim=1)

class HybridMLPPromptLearner(BaseConditionalPromptLearner):
    def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device):
        super().__init__(args, fine_classnames, clip_model, device)
        ctx_dim, dtype = clip_model.ln_final.weight.shape[0], clip_model.dtype
        print("Initializing Hybrid MLP Prompt Generator (Base + Offset).")
        self.coarse_embeddings = coarse_embeddings.to(device)
        if self.ctx_init:
            prompt = clip.tokenize(self.ctx_init).to(device)
            with torch.no_grad(): embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + self.n_ctx, :]
        else:
            ctx_vectors = torch.empty(self.n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
        self.base_prompt = nn.Parameter(ctx_vectors)
        self.mlp = nn.Sequential(nn.Linear(ctx_dim, ctx_dim // 16), nn.ReLU(), nn.Linear(ctx_dim // 16, self.n_ctx * ctx_dim))
    def forward(self, fine_to_coarse_map):
        offset = self.mlp(self.coarse_embeddings[fine_to_coarse_map]).view(self.n_fine_cls, self.n_ctx, -1)
        prompts = self.base_prompt + offset
        return torch.cat([self.token_prefix, prompts, self.token_suffix], dim=1)

class RichInputMLPPromptLearner(BaseConditionalPromptLearner):
    def __init__(self, args, fine_classnames, coarse_embeddings, fine_embeddings, clip_model, device):
        super().__init__(args, fine_classnames, clip_model, device)
        ctx_dim = clip_model.ln_final.weight.shape[0]
        print("Initializing Rich Input MLP Prompt Generator.")
        self.coarse_embeddings = coarse_embeddings.to(device)
        self.fine_embeddings = fine_embeddings.to(device)
        input_dim = ctx_dim * 2
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, ctx_dim), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(ctx_dim, self.n_ctx * ctx_dim)
        )
    def forward(self, fine_to_coarse_map):
        rich_input = torch.cat([self.fine_embeddings, self.coarse_embeddings[fine_to_coarse_map]], dim=1)
        prompts = self.mlp(rich_input).view(self.n_fine_cls, self.n_ctx, -1)
        return torch.cat([self.token_prefix, prompts, self.token_suffix], dim=1)


# ==============================================================================
# === FULL MODEL WRAPPERS ======================================================
# ==============================================================================

class CoOp_CLIP(nn.Module):
    """The standard CoOp model wrapper."""
    def __init__(self, args, clip_model, classnames, device=None, **kwargs):
        super().__init__()
        self.prompt_learner = PromptLearner(args, classnames, clip_model, device)
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
    
    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        prompts = self.prompt_learner()
        text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return self.logit_scale.exp() * image_features @ text_features.t()

class HierarchicalConcatCoOp(nn.Module):
    """Model wrapper for HierarchicalConcatPromptLearner."""
    def __init__(self, args, clip_model, fine_classnames, coarse_classnames, fine_to_coarse_map, device=None, **kwargs):
        super().__init__()
        self.prompt_learner = HierarchicalConcatPromptLearner(args, fine_classnames, coarse_classnames, fine_to_coarse_map, clip_model, device)
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        prompts = self.prompt_learner()
        text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return self.logit_scale.exp() * image_features @ text_features.t()

class SeparateLossesCoOp(nn.Module):
    """Model wrapper for FineCoarseSeparatePromptLearner, returning two sets of logits."""
    def __init__(self, args, clip_model, fine_classnames, coarse_classnames, device=None, **kwargs):
        super().__init__()
        self.prompt_learner = FineCoarseSeparatePromptLearner(args, fine_classnames, coarse_classnames, clip_model, device)
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        prompts_fine, prompts_coarse = self.prompt_learner()
        text_features_fine = self.text_encoder(prompts_fine, self.prompt_learner.tokenized_fine_prompts)
        logits_fine = self.logit_scale.exp() * image_features @ (text_features_fine / text_features_fine.norm(dim=-1, keepdim=True)).t()
        text_features_coarse = self.text_encoder(prompts_coarse, self.prompt_learner.tokenized_coarse_prompts)
        logits_coarse = self.logit_scale.exp() * image_features @ (text_features_coarse / text_features_coarse.norm(dim=-1, keepdim=True)).t()
        return logits_fine, logits_coarse

class CrossAttentionCoOp(nn.Module):
    """Model wrapper for CrossAttentionPromptLearner."""
    def __init__(self, args, clip_model, fine_classnames, coarse_classnames, fine_to_coarse_map, device=None, **kwargs):
        super().__init__()
        self.prompt_learner = CrossAttentionPromptLearner(args, fine_classnames, coarse_classnames, fine_to_coarse_map, clip_model, device)
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        prompts = self.prompt_learner()
        text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return self.logit_scale.exp() * image_features @ text_features.t()

class ConditionalCoOp(nn.Module):
    """A wrapper for simple conditional models like Coarse-Gated and Dynamic MLP."""
    def __init__(self, args, clip_model, fine_classnames, coarse_classnames, fine_to_coarse_map, coarse_embeddings, device, fine_to_coarse_tensor,  **kwargs):
        super().__init__()
        self.image_encoder, self.text_encoder = clip_model.visual, TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.fine_to_coarse_map = fine_to_coarse_map
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)

        # FIX 2 & 3: Correctly instantiate the specific prompt learner with the right arguments.
        # The original code used a generic `**learner_args` which caused positional/keyword argument mismatches.
        # This led to the "AttributeError: 'dict' object has no attribute 'to'" error.
        # Now, we explicitly call each learner with its required arguments.
        if args.training_type == "coarse_gated":
            self.prompt_learner = CoarseGatedPromptLearner(
                args, fine_classnames, n_coarse_cls=len(coarse_classnames), clip_model=clip_model, device=device
            )
        elif args.training_type == "dynamic_mlp":
            self.prompt_learner = MLPConditionedPromptLearner(
                args, fine_classnames, coarse_embeddings=coarse_embeddings, clip_model=clip_model, device=device
            )
        elif args.training_type == "additive_refinement":
            self.prompt_learner = AdditiveRefinementPromptLearner(
                args, fine_classnames, n_coarse_cls=len(coarse_classnames), clip_model=clip_model, device=device
            )
        else:
            raise ValueError(f"Unknown training_type '{args.training_type}' for ConditionalCoOp")

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        prompts = self.prompt_learner(self.fine_to_coarse_tensor)
        text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_fine_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return self.logit_scale.exp() * image_features @ text_features.t()

class ImprovedMLPCoOp(nn.Module):
    """A wrapper for more advanced MLP-based models."""
    # FIX 4: Make 'fine_embeddings' an optional argument by setting its default to None.
    # This fixes the "TypeError: missing 1 required positional argument" for models
    # like 'deeper_mlp' and 'hybrid_mlp' that don't use it.
    def __init__(self, args, clip_model, fine_classnames, coarse_classnames, fine_to_coarse_map, coarse_embeddings, device, fine_embeddings=None, **kwargs):
        super().__init__()
        self.image_encoder, self.text_encoder = clip_model.visual, TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        
        self.fine_to_coarse_map = fine_to_coarse_map

        # FIX 5: Correctly instantiate the specific MLP-based learner with the right arguments.
        # This mirrors the fix in ConditionalCoOp to prevent argument mismatch errors and crashes.
        if args.training_type == "deeper_mlp":
            self.prompt_learner = DeeperMLPPromptLearner(
                args, fine_classnames, coarse_embeddings=coarse_embeddings, clip_model=clip_model, device=device
            )
        elif args.training_type == "hybrid_mlp":
            self.prompt_learner = HybridMLPPromptLearner(
                args, fine_classnames, coarse_embeddings=coarse_embeddings, clip_model=clip_model, device=device
            )
        elif args.training_type == "rich_input_mlp":
            if fine_embeddings is None:
                raise ValueError("RichInputMLPPromptLearner requires 'fine_embeddings' to be provided.")
            self.prompt_learner = RichInputMLPPromptLearner(
                args, fine_classnames, coarse_embeddings=coarse_embeddings, fine_embeddings=fine_embeddings, clip_model=clip_model, device=device
            )
        else:
            raise ValueError(f"Unknown training_type '{args.training_type}' for ImprovedMLPCoOp")

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        prompts = self.prompt_learner(self.fine_to_coarse_map)
        text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_fine_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return self.logit_scale.exp() * image_features @ text_features.t()

class FineContextPromptLearner(FineCoarseSeparatePromptLearner):
    """
    Builds two sets of prompts like `FineCoarseSeparatePromptLearner`, but first refines
    the fine-grained context by attending to the coarse-grained context.
    """
    def __init__(self, args, fine_classnames, coarse_classnames, clip_model, device):
        super().__init__(args, fine_classnames, coarse_classnames, clip_model, device)
        self.cross_attn = nn.MultiheadAttention(embed_dim=self.ctx_dim, num_heads=1, batch_first=True, dtype=self.dtype)

    def forward(self):
        # Refine fine_ctx by using it as a query to the coarse_ctx
        q = self.fine_ctx.unsqueeze(0)        # Query: [1, n_fine_ctx, dim]
        k = v = self.coarse_ctx.unsqueeze(0)  # Key/Value: [1, n_coarse_ctx, dim]
        refined_fine_ctx, _ = self.cross_attn(q, k, v)
        
        # Build prompts using the newly refined fine-grained context
        fine_ctx_expanded = refined_fine_ctx.squeeze(0).unsqueeze(0).expand(self.n_fine_cls, -1, -1)
        fine_prompts = torch.cat([self.token_prefix_fine, fine_ctx_expanded, self.token_suffix_fine], dim=1)
        
        # Coarse prompts are built as usual
        coarse_ctx_expanded = self.coarse_ctx.unsqueeze(0).expand(self.n_coarse_cls, -1, -1)
        coarse_prompts = torch.cat([self.token_prefix_coarse, coarse_ctx_expanded, self.token_suffix_coarse], dim=1)

        return fine_prompts, coarse_prompts


    
class FineContextCoOp(nn.Module):
    """Model wrapper for `FineContextPromptLearner`, returning two sets of logits."""
    def __init__(self, args, clip_model, fine_classnames, coarse_classnames, device=None, **kwargs):
        super().__init__()
        self.prompt_learner = FineContextPromptLearner(args, fine_classnames, coarse_classnames, clip_model, device)
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        prompts_fine, prompts_coarse = self.prompt_learner()

        text_features_fine = self.text_encoder(prompts_fine, self.prompt_learner.tokenized_fine_prompts)
        logits_fine = self.logit_scale.exp() * image_features @ (text_features_fine / text_features_fine.norm(dim=-1, keepdim=True)).t()
        
        text_features_coarse = self.text_encoder(prompts_coarse, self.prompt_learner.tokenized_coarse_prompts)
        logits_coarse = self.logit_scale.exp() * image_features @ (text_features_coarse / text_features_coarse.norm(dim=-1, keepdim=True)).t()
        
        return logits_fine, logits_coarse
    
    
# Add this at the end of models.py

# ==============================================================================
# === NEW MODEL 1: TWO-STAGE HIERARCHICAL REFINEMENT ============================
# ==============================================================================

class TwoStageHierarchicalLearner(nn.Module):
    """
    A prompt learner for two-stage training.
    
    - Stage 1: Learns a base context for each fine-grained class (like CoOp).
    - Stage 2: Freezes the base context and learns an MLP that generates a 
               hierarchical prefix based on coarse-class embeddings.
    """
    def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device):
        super().__init__()
        # --- General Config ---
        self.n_fine_cls = len(fine_classnames)
        self.dtype = clip_model.dtype
        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        self.device = device
        self.stage = 1  # Start in stage 1

        # --- Fine-Grained Context (for Stage 1) ---
        fine_n_ctx = args.n_ctx
        fine_ctx_init = args.ctx_init.replace("_", " ") if args.ctx_init else ""
        if fine_ctx_init:
            fine_n_ctx = len(fine_ctx_init.split(" "))
            prompt = clip.tokenize(fine_ctx_init).to(device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(self.dtype)
            fine_ctx_vectors = embedding[0, 1 : 1 + fine_n_ctx, :]
        else:
            fine_ctx_vectors = torch.empty(fine_n_ctx, self.ctx_dim, dtype=self.dtype)
            nn.init.normal_(fine_ctx_vectors, std=0.02)
        
        self.fine_ctx = nn.Parameter(fine_ctx_vectors) # Learnable in Stage 1, frozen in Stage 2
        print(f"Initialized Stage 1 fine-context with {fine_n_ctx} vectors.")

        # --- Coarse-Grained MLP (for Stage 2) ---
        self.coarse_embeddings = coarse_embeddings.to(device)
        coarse_n_ctx = getattr(args, 'coarse_n_ctx', 8) # Define num tokens for hierarchical prefix
        self.coarse_n_ctx = coarse_n_ctx
        self.mlp = nn.Sequential(
            nn.Linear(self.ctx_dim, self.ctx_dim // 8),
            nn.ReLU(),
            nn.Linear(self.ctx_dim // 8, coarse_n_ctx * self.ctx_dim)
        )
        print(f"Initialized Stage 2 MLP to generate {coarse_n_ctx} hierarchical prefix vectors.")
        
        # --- Prompt Assembly Buffers ---
        prompt_prefix = " ".join(["X"] * (coarse_n_ctx + fine_n_ctx))
        prompts = [prompt_prefix + " " + name.replace("_", " ") + "." for name in fine_classnames]
        
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(self.dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + coarse_n_ctx + fine_n_ctx:, :])
        self.tokenized_prompts = tokenized_prompts

    def forward(self, fine_to_coarse_map):
        # Expand fine_ctx for all classes
        fine_ctx = self.fine_ctx.unsqueeze(0).expand(self.n_fine_cls, -1, -1)

        if self.stage == 1:
            # In stage 1, the coarse prefix is just a zero vector and not used
            coarse_prefix_ctx = torch.zeros(self.n_fine_cls, self.coarse_n_ctx, self.ctx_dim).to(self.device)
        else: # Stage 2
            # Generate the hierarchical prefix using the MLP
            coarse_prefix_ctx = self.mlp(self.coarse_embeddings[fine_to_coarse_map]).view(self.n_fine_cls, self.coarse_n_ctx, -1)

        # Concatenate [SOS, coarse_prefix, fine_ctx, suffix]
        return torch.cat([self.token_prefix, coarse_prefix_ctx, fine_ctx, self.token_suffix], dim=1)


class TwoStageCoOp(nn.Module):
    """ Wrapper for the TwoStageHierarchicalLearner """
    def __init__(self, args, clip_model, fine_classnames, coarse_embeddings, fine_to_coarse_tensor, device, **kwargs):
        super().__init__()
        self.prompt_learner = TwoStageHierarchicalLearner(args, fine_classnames, coarse_embeddings, clip_model, device)
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        prompts = self.prompt_learner(self.fine_to_coarse_tensor)
        text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return self.logit_scale.exp() * image_features @ text_features.t()

    def parameters_stage1(self):
        # Yields parameters for the first stage of training
        yield self.prompt_learner.fine_ctx
        yield self.logit_scale
        
    def parameters_stage2(self):
        # Yields parameters for the second stage of training
        yield from self.prompt_learner.mlp.parameters()
        yield self.logit_scale # Logit scale can be fine-tuned in both stages
        
# Add this at the end of models.py

# ==============================================================================
# === NEW MODEL 3: HIERARCHICAL GATING =========================================
# ==============================================================================

class HierarchicalGatedLearner(BaseConditionalPromptLearner):
    """
    Learns a base prompt and uses a coarse-class conditioned MLP to
    generate a 'gate' that modulates the base prompt.
    """
    def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device):
        super().__init__(args, fine_classnames, clip_model, device)
        ctx_dim, dtype = clip_model.ln_final.weight.shape[0], clip_model.dtype
        print("Initializing Hierarchical Gating Prompt Generator.")
        
        # Base prompt, shared by all classes
        if self.ctx_init:
            prompt = clip.tokenize(self.ctx_init).to(device)
            with torch.no_grad(): embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + self.n_ctx, :]
        else:
            ctx_vectors = torch.empty(self.n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
        self.base_prompt = nn.Parameter(ctx_vectors)
        
        # Gating network
        self.coarse_embeddings = coarse_embeddings.to(device)
        self.gate_mlp = nn.Sequential(
            nn.Linear(ctx_dim, ctx_dim // 4),
            nn.ReLU(),
            nn.Linear(ctx_dim // 4, self.n_ctx * ctx_dim)
        )
        
    def forward(self, fine_to_coarse_map):
        # Generate the gate from coarse embeddings
        # The gate is shaped to match the base prompt
        gate = self.gate_mlp(self.coarse_embeddings[fine_to_coarse_map]).view(self.n_fine_cls, self.n_ctx, -1)
        gate = torch.sigmoid(gate) # Use sigmoid to scale between 0 and 1
        
        # Modulate the base prompt
        # Expand base prompt for all classes and apply the specific gate
        gated_prompts = self.base_prompt.unsqueeze(0) * gate
        
        return torch.cat([self.token_prefix, gated_prompts, self.token_suffix], dim=1)


class HierarchicalGatedCoOp(nn.Module):
    """ Wrapper for the HierarchicalGatedLearner """
    def __init__(self, args, clip_model, fine_classnames, coarse_embeddings, fine_to_coarse_tensor, device, **kwargs):
        super().__init__()
        self.prompt_learner = HierarchicalGatedLearner(args, fine_classnames, coarse_embeddings, clip_model, device)
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        prompts = self.prompt_learner(self.fine_to_coarse_tensor)
        text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_fine_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return self.logit_scale.exp() * image_features @ text_features.t()
    
class JointHierarchicalCoOp(nn.Module):
    """
    Wrapper for a learner that trains a base context and a hierarchical 
    MLP-prefix jointly from the beginning.
    """
    def __init__(self, args, clip_model, fine_classnames, coarse_embeddings, fine_to_coarse_tensor, device, **kwargs):
        super().__init__()
        # We can reuse the TwoStage learner, but we'll set its stage to 2 permanently
        # and ensure all its parameters are trainable.
        self.prompt_learner = TwoStageHierarchicalLearner(args, fine_classnames, coarse_embeddings, clip_model, device)
        self.prompt_learner.stage = 2 # Always generate the full hierarchical prompt
        
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)
        
        print("Initialized JointHierarchicalCoOp. All parameters (fine_ctx and mlp) are trainable.")

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        prompts = self.prompt_learner(self.fine_to_coarse_tensor)
        text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return self.logit_scale.exp() * image_features @ text_features.t()
    
    
# ==============================================================================
# === NEW MODEL ARCHITECTURES (TO BE ADDED TO models.py) =======================
# ==============================================================================

# --- Idea 1: Joint Hierarchical Learning with a Richer MLP Input ---
# This model learns a shared fine-grained context and uses an MLP to generate a 
# prefix based on BOTH the coarse and fine class embeddings.

class RichInputHierarchicalLearner(nn.Module):
    """
    A learner for a joint hierarchical model that uses both coarse and
    fine class embeddings as input to the MLP that generates a prefix.
    It learns a separate, shared `fine_ctx` as a base.
    """
    def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device):
        super().__init__()
        # --- Get configs from args and model ---
        self.coarse_n_ctx = getattr(args, 'coarse_n_ctx', 8)
        self.fine_n_ctx = args.n_ctx
        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        self.dtype = clip_model.dtype
        self.device = device
        self.n_fine_cls = len(fine_classnames)

        print(f"Initializing Rich Input Hierarchical Learner. Prefix length: {self.coarse_n_ctx}, Base length: {self.fine_n_ctx}.")

        # --- A. Learnable base context for the fine-grained part (shared foundation) ---
        fine_ctx_vectors = torch.empty(self.fine_n_ctx, self.ctx_dim, dtype=self.dtype)
        nn.init.normal_(fine_ctx_vectors, std=0.02)
        self.fine_ctx = nn.Parameter(fine_ctx_vectors)
        
        # --- B. Get pre-computed embeddings for the MLP input ---
        self.coarse_embeddings = coarse_embeddings.to(device)
        with torch.no_grad():
            fine_prompts = ["a photo of a " + name.replace("_", " ") + "." for name in fine_classnames]
            tokenized_fine = clip.tokenize(fine_prompts).to(device)
            self.fine_embeddings = clip_model.encode_text(tokenized_fine).type(self.dtype)

        # --- C. MLP takes a richer, concatenated input ---
        mlp_input_dim = self.ctx_dim * 2 # coarse_emb + fine_emb
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, self.ctx_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(self.ctx_dim, self.coarse_n_ctx * self.ctx_dim)
        )
        
        # --- D. Setup prompt token buffers for final assembly ---
        prompt_prefix = " ".join(["X"] * (self.coarse_n_ctx + self.fine_n_ctx))
        prompts = [prompt_prefix + " " + name.replace("_", " ") + "." for name in fine_classnames]
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(self.dtype)
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + self.coarse_n_ctx + self.fine_n_ctx:, :])
        self.tokenized_prompts = tokenized_prompts

    def forward(self, fine_to_coarse_map):
        # 1. Prepare the rich input for the MLP
        coarse_input = self.coarse_embeddings[fine_to_coarse_map]
        fine_input = self.fine_embeddings
        rich_input = torch.cat([coarse_input, fine_input], dim=1)
        
        # 2. Generate the coarse prefix from the MLP
        coarse_prefix_ctx = self.mlp(rich_input).view(self.n_fine_cls, self.coarse_n_ctx, -1)
        
        # 3. Get the learnable shared fine context
        fine_ctx = self.fine_ctx.unsqueeze(0).expand(self.n_fine_cls, -1, -1)
        
        # 4. Assemble the final prompt: [prefix] + [base] + [class]
        return torch.cat([self.token_prefix, coarse_prefix_ctx, fine_ctx, self.token_suffix], dim=1)

class RichInputHierarchicalCoOp(nn.Module):
    """ Wrapper for the RichInputHierarchicalLearner. """
    def __init__(self, args, clip_model, fine_classnames, coarse_embeddings, fine_to_coarse_tensor, device, **kwargs):
        super().__init__()
        self.prompt_learner = RichInputHierarchicalLearner(args, fine_classnames, coarse_embeddings, clip_model, device)
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        prompts = self.prompt_learner(self.fine_to_coarse_tensor)
        text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return self.logit_scale.exp() * image_features @ text_features.t()


# --- Idea 2: A More Powerful Generator (Transformer instead of MLP) ---
# This model replaces the simple MLP prefix generator with a more powerful
# Transformer Encoder layer to create a higher-quality prompt prefix.

class TransformerGeneratorLearner(TwoStageHierarchicalLearner):
    """ Replaces the simple MLP from TwoStageHierarchicalLearner with a Transformer. """
    def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device):
        # Inherit __init__ to get self.fine_ctx, self.coarse_embeddings, etc.
        super().__init__(args, fine_classnames, coarse_embeddings, clip_model, device)
        print("Initializing Transformer-based Hierarchical Learner.")
        
        # Define the new generator architecture
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=self.ctx_dim,
            nhead=4, # Number of attention heads
            dim_feedforward=self.ctx_dim * 2, # Hidden layer size in the FFN
            dropout=0.1,
            activation='gelu', # GELU is common in modern transformers
            batch_first=True
        )
        self.transformer_generator = nn.TransformerEncoder(transformer_layer, num_layers=2)

        # A learnable set of "query" tokens. The Transformer will transform these
        # into the final prefix, guided by the coarse class embedding.
        self.prefix_query_tokens = nn.Parameter(torch.randn(1, self.coarse_n_ctx, self.ctx_dim))
        
        # A linear layer to project the coarse embedding before adding it
        self.conditioning_proj = nn.Linear(self.ctx_dim, self.ctx_dim)

    def forward(self, fine_to_coarse_map):
        fine_ctx = self.fine_ctx.unsqueeze(0).expand(self.n_fine_cls, -1, -1)
        
        # Use the logic from the parent class for Stage 1 (generating a zero prefix)
        if self.stage == 1:
            coarse_prefix_ctx = torch.zeros(self.n_fine_cls, self.coarse_n_ctx, self.ctx_dim).to(self.device)
        else: 
            # In Stage 2 (or Joint mode), use the Transformer
            coarse_embs = self.coarse_embeddings[fine_to_coarse_map] # Shape: [n_cls, ctx_dim]
            
            # 1. Project the coarse embedding to serve as a conditioning signal
            conditioning = self.conditioning_proj(coarse_embs).unsqueeze(1) # Shape: [n_cls, 1, ctx_dim]
            
            # 2. Expand the learnable query tokens for each class in the batch
            query = self.prefix_query_tokens.expand(self.n_fine_cls, -1, -1) # Shape: [n_cls, coarse_n_ctx, ctx_dim]
            
            # 3. Add the conditioning signal to the query. This "informs" the query about the coarse class.
            transformer_input = query + conditioning
            
            # 4. Pass through the transformer to generate the final prefix
            coarse_prefix_ctx = self.transformer_generator(transformer_input)
            
        return torch.cat([self.token_prefix, coarse_prefix_ctx, fine_ctx, self.token_suffix], dim=1)

class TransformerHierarchicalCoOp(JointHierarchicalCoOp):
    """ Wrapper for the TransformerGeneratorLearner, intended for joint training. """
    def __init__(self, args, clip_model, fine_classnames, coarse_embeddings, fine_to_coarse_tensor, device, **kwargs):
        # We don't call the parent __init__ because we need to construct a different learner
        super(JointHierarchicalCoOp, self).__init__() # Call grandparent __init__
        self.prompt_learner = TransformerGeneratorLearner(args, fine_classnames, coarse_embeddings, clip_model, device)
        self.prompt_learner.stage = 2 # Ensure it runs in joint mode by default
        
        # Copy the rest of the standard wrapper attributes
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)


# --- Idea 3: More Sophisticated Interaction (Cross-Attention Refinement) ---
# This model refines the fine_ctx by making it "attend to" the static, pre-computed
# coarse class embedding, allowing for a flexible, non-linear fusion of information.

class CrossAttentionRefinementLearner(TwoStageHierarchicalLearner):
    """ Refines the fine_ctx by making it attend to the coarse class embeddings. """
    def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device):
        super().__init__(args, fine_classnames, coarse_embeddings, clip_model, device)
        print("Initializing Cross-Attention Refinement Learner.")
        
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.ctx_dim, 
            num_heads=8, # More heads can capture more complex relationships
            dropout=0.1, 
            batch_first=True
        )
        # This model only has one context, so we reset the tokenizers
        self._setup_prompt_buffers(args, fine_classnames, clip_model, device)

    def _setup_prompt_buffers(self, args, fine_classnames, clip_model, device):
        prompt_prefix = " ".join(["X"] * args.n_ctx)
        prompts = [prompt_prefix + " " + name.replace("_", " ") + "." for name in fine_classnames]
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(self.dtype)
        
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + args.n_ctx:, :])
        self.tokenized_prompts = tokenized_prompts

    def forward(self, fine_to_coarse_map):
        # The base learnable prompt context
        fine_ctx = self.fine_ctx.unsqueeze(0).expand(self.n_fine_cls, -1, -1)
        
        # In Stage 2 (or Joint mode), refine fine_ctx using attention
        if self.stage == 2:
            coarse_embs = self.coarse_embeddings[fine_to_coarse_map]
            
            # The fine_ctx tokens are the "queries" asking for information
            q = fine_ctx
            # The coarse embedding is the "context" to get information from (Key and Value)
            k = v = coarse_embs.unsqueeze(1) # Shape -> [n_cls, 1, ctx_dim]
            
            # The attention mechanism allows each token in q to 'look at' k/v
            refined_info, _ = self.cross_attention(query=q, key=k, value=v)
            
            # The final context is the original plus the refinement (residual connection)
            final_ctx = fine_ctx + refined_info
        else: # In Stage 1, it's just the original, unrefined fine_ctx
            final_ctx = fine_ctx
        
        return torch.cat([self.token_prefix, final_ctx, self.token_suffix], dim=1)


class CrossAttentionHierarchicalCoOp(JointHierarchicalCoOp):
    """ Wrapper for the CrossAttentionRefinementLearner, intended for joint training. """
    def __init__(self, args, clip_model, fine_classnames, coarse_embeddings, fine_to_coarse_tensor, device, **kwargs):
        super(JointHierarchicalCoOp, self).__init__()
        self.prompt_learner = CrossAttentionRefinementLearner(args, fine_classnames, coarse_embeddings, clip_model, device)
        self.prompt_learner.stage = 2 # Ensure it runs in joint mode
        
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)
        
# ==============================================================================
# === NEW MODEL: POST-HOC HIERARCHICAL REFINEMENT ============================
# ==============================================================================
class PostHocRefinementLearner(nn.Module):
    """
    A learner designed for Stage 2 post-hoc refinement.
    It has a frozen fine-grained context and a learnable, MLP-generated coarse prefix.
    """
    def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device):
        super().__init__()
        # --- Basic Config ---
        self.n_fine_cls = len(fine_classnames)
        self.dtype = clip_model.dtype
        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        self.device = device
        
        # --- Part A: The FROZEN Fine-Grained Context ---
        self.fine_n_ctx = args.n_ctx
        fine_ctx_vectors = torch.empty(self.fine_n_ctx, self.ctx_dim, dtype=self.dtype)
        nn.init.normal_(fine_ctx_vectors, std=0.02)
        self.fine_ctx = nn.Parameter(fine_ctx_vectors, requires_grad=False) # FROZEN
        print(f"Initialized FROZEN fine-grained context with {self.fine_n_ctx} vectors.")

        # --- Part B: The LEARNABLE Coarse-Grained MLP ---
        self.coarse_embeddings = coarse_embeddings.to(device)
        self.coarse_n_ctx = getattr(args, 'coarse_n_ctx', 8)
        self.mlp = nn.Sequential(
            nn.Linear(self.ctx_dim, self.ctx_dim // 8),
            nn.ReLU(),
            nn.Linear(self.ctx_dim // 8, self.coarse_n_ctx * self.ctx_dim)
        )
        print(f"Initialized LEARNABLE MLP to generate {self.coarse_n_ctx} hierarchical prefix vectors.")
        
        # --- Part C: Prompt Assembly Buffers ---
        prompt_prefix = " ".join(["X"] * (self.coarse_n_ctx + self.fine_n_ctx))
        prompts = [prompt_prefix + " " + name.replace("_", " ") + "." for name in fine_classnames]
        
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(self.dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + self.coarse_n_ctx + self.fine_n_ctx:, :])
        self.tokenized_prompts = tokenized_prompts

    def forward(self, fine_to_coarse_map):
        coarse_prefix_ctx = self.mlp(self.coarse_embeddings[fine_to_coarse_map]).view(
            self.n_fine_cls, self.coarse_n_ctx, -1
        )
        fine_ctx = self.fine_ctx.unsqueeze(0).expand(self.n_fine_cls, -1, -1)
        
        # 3. Assemble the final prompt
        return torch.cat([
            self.token_prefix, 
            coarse_prefix_ctx,
            fine_ctx,
            self.token_suffix
        ], dim=1) # BUG FIX: Concatenate along the sequence dimension (dim=1), not the feature dimension (dim=2)


class PostHocRefinerCoOp(nn.Module):
    """
    Wrapper for the PostHocRefinementLearner. Includes a method to load weights
    from a standard CoOp model.
    """
    def __init__(self, args, clip_model, fine_classnames, coarse_embeddings, fine_to_coarse_tensor, device, **kwargs):
        super().__init__()
        self.prompt_learner = PostHocRefinementLearner(args, fine_classnames, coarse_embeddings, clip_model, device)
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        prompts = self.prompt_learner(self.fine_to_coarse_tensor)
        text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return self.logit_scale.exp() * image_features @ text_features.t()

    def load_state_from_coop(self, coop_model_state_dict):
        """
        Initializes the frozen fine_ctx and logit_scale from a pre-trained CoOp model's state dict.
        """
        if 'prompt_learner.ctx' in coop_model_state_dict:
            coop_ctx = coop_model_state_dict['prompt_learner.ctx']
            with torch.no_grad():
                self.prompt_learner.fine_ctx.copy_(coop_ctx)
            print("Successfully loaded 'fine_ctx' from the pre-trained CoOp model.")
        else:
            print("Warning: 'prompt_learner.ctx' not found in the provided state dictionary.")
            
        if 'logit_scale' in coop_model_state_dict:
            self.logit_scale.data = coop_model_state_dict['logit_scale']
            print("Successfully loaded 'logit_scale' from the pre-trained CoOp model.")
            
# ==============================================================================
# === NEW DUAL-MLP MODELS (ADD TO models.py) ===================================
# ==============================================================================

# --- Base Learner for All Three Models ---
# This class contains the core architecture with two MLPs. It is not used directly.
# class DualMLPLearner(nn.Module):
#     """
#     A base learner that generates a prompt from two concatenated parts,
#     each produced by its own MLP.
#     - Coarse part: `self.coarse_mlp`
#     - Fine part: `self.fine_mlp`
#     The inputs to these MLPs are defined by the subclass.
#     """
#     def __init__(self, args, fine_classnames, clip_model, device, fine_to_coarse):
#         super().__init__()
#         # --- Basic Config ---
#         self.n_fine_cls = len(fine_classnames)
#         self.dtype = clip_model.dtype
#         self.ctx_dim = clip_model.ln_final.weight.shape[0]
#         self.device = device
#         self.fine_to_coarse = fine_to_coarse
        
#         print("args in Dual Embedding MLP Learner", args )
        
#         # Define context lengths from args
#         self.coarse_n_ctx = getattr(args, 'coarse_n_ctx', 4)
#         self.fine_n_ctx = args.n_ctx
        
#         # --- Architecture: Two separate MLPs ---
#         self.coarse_mlp = nn.Sequential(
#             nn.Linear(self.ctx_dim, self.ctx_dim // 8), nn.ReLU(),
#             nn.Linear(self.ctx_dim // 8, self.coarse_n_ctx * self.ctx_dim)
#         )
#         self.fine_mlp = nn.Sequential(
#             nn.Linear(self.ctx_dim, self.ctx_dim // 8), nn.ReLU(),
#             nn.Linear(self.ctx_dim // 8, self.fine_n_ctx * self.ctx_dim)
#         )
        
#         # --- Prompt Assembly Buffers ---
#         prompt_prefix = " ".join(["X"] * (self.coarse_n_ctx + self.fine_n_ctx))
#         # prompts = []
#         # for name in fine_classnames:
#         #     prompts.append(f"A photo of type {fine_to_coarse[name]} a photo of a {name}")
            
#         # print("prompt", prompts )
#         prompts = [prompt_prefix + " " + name.replace("_", " ") + "." for name in fine_classnames]
        
#         tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
#         with torch.no_grad():
#             embedding = clip_model.token_embedding(tokenized_prompts).type(self.dtype)

#         self.register_buffer("token_prefix", embedding[:, :1, :])
#         # self.register_buffer("token_coarse_class", embedding[:, 1 + self.coarse_n_ctx: 2+self.coarse_n_ctx, :])
#         # self.register_buffer("token__coarse_class", embedding[:, 1 + self.coarse_n_ctx: 2+self.coarse_n_ctx, :])
        
#         self.register_buffer("token_suffix", embedding[:, 1 + self.coarse_n_ctx + self.fine_n_ctx:, :])
#         self.tokenized_prompts = tokenized_prompts

#     def forward(self, coarse_ctx_parts, fine_ctx_parts):
#         """ Assembles the final prompt from the generated parts. """
#         prompt = torch.cat([
#             self.token_prefix,
#             coarse_ctx_parts,
#             # self.token_coarse_class,
#             fine_ctx_parts,
#             self.token_suffix
#         ], dim=1)
#         # print("final prompt", prompt)
#         return prompt


class DualMLPLearner(nn.Module):
    def __init__(self, args, fine_classnames, clip_model, device, fine_to_coarse):
        super().__init__()
        self.n_fine_cls = len(fine_classnames)
        self.dtype = clip_model.dtype
        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        self.device = device
        self.fine_to_coarse = fine_to_coarse
        self.coarse_n_ctx = getattr(args, 'coarse_n_ctx', 4)
        self.fine_n_ctx = args.n_ctx
        
        self.coarse_mlp = nn.Sequential(
            nn.Linear(self.ctx_dim, self.ctx_dim // 8), nn.ReLU(),
            nn.Linear(self.ctx_dim // 8, self.coarse_n_ctx * self.ctx_dim)
        )
        self.fine_mlp = nn.Sequential(
            nn.Linear(self.ctx_dim, self.ctx_dim // 8), nn.ReLU(),
            nn.Linear(self.ctx_dim // 8, self.fine_n_ctx * self.ctx_dim)
        )
        
        prompt_prefix = " ".join(["X"] * (self.coarse_n_ctx + self.fine_n_ctx))
        prompts = [prompt_prefix + " " + name.replace("_", " ") + "." for name in fine_classnames]
        
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(self.dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + self.coarse_n_ctx + self.fine_n_ctx:, :])
        self.tokenized_prompts = tokenized_prompts

    def forward(self, coarse_ctx_parts, fine_ctx_parts):
        """ Assembles the final prompt from the generated parts. """
        
        # --- THIS IS THE FIX ---
        # The context parts can have a batch size of either n_fine_cls (static prompts)
        # or batch_size * n_fine_cls (dynamic prompts). We need to match the prefix/suffix.
        current_batch_size = coarse_ctx_parts.shape[0]
        
        if current_batch_size == self.n_fine_cls:
            # Static case: batch sizes already match.
            prefix = self.token_prefix
            suffix = self.token_suffix
        else:
            # Dynamic case: repeat the prefix and suffix to match the new batch size.
            num_repeats = current_batch_size // self.n_fine_cls
            prefix = self.token_prefix.repeat(num_repeats, 1, 1)
            suffix = self.token_suffix.repeat(num_repeats, 1, 1)

        prompt = torch.cat([
            prefix,
            coarse_ctx_parts,
            fine_ctx_parts,
            suffix
        ], dim=1)
        
        return prompt

# --- Model 1: MLP(coarse_emb) + MLP(fine_emb) ---
class DualEmbeddingMLPLearner(DualMLPLearner):
    def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device, fine_to_coarse):
        super().__init__(args, fine_classnames, clip_model, device, fine_to_coarse)
        print("Initialized Dual Embedding MLP Learner (Model 1).")
        print("fine_to_coarse", fine_to_coarse)
        
        # Pre-compute embeddings needed as input to the MLPs
        self.coarse_embeddings = coarse_embeddings.to(device)
        with torch.no_grad():
            # fine_prompts = [f"a photo of a" for name in fine_classnames]
            
            fine_prompts = [f"a photo of a {name.replace('_', ' ')}." for name in fine_classnames]
            self.fine_embeddings = clip_model.encode_text(clip.tokenize(fine_prompts).to(device)).type(self.dtype)
            
    def forward(self, fine_to_coarse_map):
        # Generate each part of the context using the respective embedding
        coarse_ctx = self.coarse_mlp(self.coarse_embeddings[fine_to_coarse_map]).view(self.n_fine_cls, self.coarse_n_ctx, -1)
        fine_ctx = self.fine_mlp(self.fine_embeddings).view(self.n_fine_cls, self.fine_n_ctx, -1)
        
        # Use the base class's forward method to assemble the prompt
        return super().forward(coarse_ctx, fine_ctx, )


# --- Model 2: MLP(coarse_emb) + MLP(base_emb) ---
class ContextualMLPLearner(DualMLPLearner):
    def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device):
        super().__init__(args, fine_classnames, clip_model, device)
        print("Initialized Contextual MLP Learner (Model 2).")

        self.coarse_embeddings = coarse_embeddings.to(device)
        # Create a static, non-learnable "base" embedding for the fine_mlp
        with torch.no_grad():
            base_prompt = "a photo of a"
            base_emb = clip_model.encode_text(clip.tokenize(base_prompt).to(device)).type(self.dtype)
            self.register_buffer("base_embedding", base_emb)
    
    def forward(self, fine_to_coarse_map):
        # Coarse part is dynamic per class
        coarse_ctx = self.coarse_mlp(self.coarse_embeddings[fine_to_coarse_map]).view(self.n_fine_cls, self.coarse_n_ctx, -1)
        # Fine part is static, generated from the same base embedding for all classes
        fine_ctx = self.fine_mlp(self.base_embedding).view(1, self.fine_n_ctx, -1).expand(self.n_fine_cls, -1, -1)
        
        return super().forward(coarse_ctx, fine_ctx)


# --- Model 3: MLP(learnable_memory) + MLP(base_emb) ---
class RefinedMemoryMLPLearner(DualMLPLearner):
    def __init__(self, args, fine_classnames, coarse_classnames, clip_model, device):
        super().__init__(args, fine_classnames, clip_model, device)
        n_coarse_cls = len(coarse_classnames)
        print("Initialized Refined Memory MLP Learner (Model 3).")

        # Part A: A learnable tensor (memory) for each coarse class, replaces coarse_embeddings
        self.coarse_class_memory = nn.Parameter(torch.randn(n_coarse_cls, self.ctx_dim))
        nn.init.normal_(self.coarse_class_memory, std=0.02)
        
        # Part B: Static base embedding for the fine_mlp, same as Model 2
        with torch.no_grad():
            base_prompt = "a photo of a"
            base_emb = clip_model.encode_text(clip.tokenize(base_prompt).to(device)).type(self.dtype)
            self.register_buffer("base_embedding", base_emb)

    def forward(self, fine_to_coarse_map):
        # Coarse part is generated from the learnable memory, selected by coarse class
        coarse_ctx = self.coarse_mlp(self.coarse_class_memory[fine_to_coarse_map]).view(self.n_fine_cls, self.coarse_n_ctx, -1)
        # Fine part is static, same as Model 2
        fine_ctx = self.fine_mlp(self.base_embedding).view(1, self.fine_n_ctx, -1).expand(self.n_fine_cls, -1, -1)

        return super().forward(coarse_ctx, fine_ctx)

# class AttentiveImageCoarseLearner(DualMLPLearner):
#     def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device, fine_to_coarse):
#         super().__init__(args, fine_classnames, clip_model, device, fine_to_coarse)
#         print("Initialized Attentive Image-Coarse Learner (AIC-HiP).")
#         self.image_mlp = nn.Sequential(
#             nn.Linear(self.ctx_dim, self.ctx_dim // 8), nn.ReLU(),
#             nn.Linear(self.ctx_dim // 8, self.ctx_dim)
#         )
#         self.coarse_embeddings = coarse_embeddings.to(device)
#         with torch.no_grad():
#             fine_prompts = [f"a photo of a {name.replace('_', ' ')}." for name in fine_classnames]
#             self.fine_embeddings = clip_model.encode_text(clip.tokenize(fine_prompts).to(device)).type(self.dtype)

#     def forward(self, image_features):
#         batch_size = image_features.shape[0]
#         image_query = self.image_mlp(image_features)
#         attn_scores = torch.matmul(image_query, self.coarse_embeddings.t())
#         attn_weights = F.softmax(attn_scores, dim=-1)
#         all_coarse_ctx = self.coarse_mlp(self.coarse_embeddings).view(-1, self.coarse_n_ctx, self.ctx_dim)
#         img_coarse_ctx = torch.einsum('bj,jcd->bcd', attn_weights, all_coarse_ctx)
#         fine_ctx = self.fine_mlp(self.fine_embeddings).view(self.n_fine_cls, self.fine_n_ctx, -1)
#         img_coarse_ctx_expanded = img_coarse_ctx.unsqueeze(1).expand(-1, self.n_fine_cls, -1, -1)
#         fine_ctx_expanded = fine_ctx.unsqueeze(0).expand(batch_size, -1, -1, -1)
#         coarse_ctx_parts = img_coarse_ctx_expanded.reshape(-1, self.coarse_n_ctx, self.ctx_dim)
#         fine_ctx_parts = fine_ctx_expanded.reshape(-1, self.fine_n_ctx, self.ctx_dim)
#         return super().forward(coarse_ctx_parts, fine_ctx_parts)


class AttentiveImageCoarseLearner(DualMLPLearner):
    def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device, fine_to_coarse):
        # We call the super init first as it defines self.ctx_dim (text dim)
        super().__init__(args, fine_classnames, clip_model, device, fine_to_coarse)
        print("Initialized Attentive Image-Coarse Learner (AIC-HiP).")

        # --- THIS IS THE FIX ---
        # 1. Define the visual dimension correctly from the visual part of the model.
        vis_dim = clip_model.visual.output_dim
        
        # 2. Use vis_dim as the input dimension for the image_mlp.
        #    The output dimension should match the text dimension (self.ctx_dim)
        #    so it can be compared with self.coarse_embeddings.
        self.image_mlp = nn.Sequential(
            nn.Linear(vis_dim, self.ctx_dim // 8),  # Input is from visual encoder
            nn.ReLU(),
            nn.Linear(self.ctx_dim // 8 , self.ctx_dim) # Output matches text embedding dim
        )
        # --- END OF FIX ---
        
        # This part remains the same
        self.coarse_embeddings = coarse_embeddings.to(device)
        with torch.no_grad():
            fine_prompts = [f"a photo of a {name.replace('_', ' ')}." for name in fine_classnames]
            self.fine_embeddings = clip_model.encode_text(clip.tokenize(fine_prompts).to(device)).type(self.dtype)

    def forward(self, image_features):
        # The forward pass logic is correct and does not need to change.
        batch_size = image_features.shape[0]
        
        # image_features has shape [batch_size, vis_dim]
        image_query = self.image_mlp(image_features) # Output shape: [batch_size, ctx_dim]
        
        # attn_scores: [batch_size, n_coarse_cls]
        attn_scores = torch.matmul(image_query, self.coarse_embeddings.t())
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        # all_coarse_ctx: [n_coarse_cls, coarse_n_ctx, ctx_dim]
        all_coarse_ctx = self.coarse_mlp(self.coarse_embeddings).view(-1, self.coarse_n_ctx, self.ctx_dim)
        
        # img_coarse_ctx: [batch_size, coarse_n_ctx, ctx_dim]
        img_coarse_ctx = torch.einsum('bj,jcd->bcd', attn_weights, all_coarse_ctx)
        
        # fine_ctx: [n_fine_cls, fine_n_ctx, ctx_dim]
        fine_ctx = self.fine_mlp(self.fine_embeddings).view(self.n_fine_cls, self.fine_n_ctx, -1)
        
        # Reshaping and expansion for batch processing
        img_coarse_ctx_expanded = img_coarse_ctx.unsqueeze(1).expand(-1, self.n_fine_cls, -1, -1)
        fine_ctx_expanded = fine_ctx.unsqueeze(0).expand(batch_size, -1, -1, -1)
        
        coarse_ctx_parts = img_coarse_ctx_expanded.reshape(-1, self.coarse_n_ctx, self.ctx_dim)
        fine_ctx_parts = fine_ctx_expanded.reshape(-1, self.fine_n_ctx, self.ctx_dim)
        
        # Call the corrected base forward method for prompt assembly
        return super().forward(coarse_ctx_parts, fine_ctx_parts)
# --- CORRECTED MAIN WRAPPER: DualMLPCoOp ---
class DualMLPCoOp(nn.Module):
    def __init__(self, args, clip_model, fine_classnames, coarse_classnames, coarse_embeddings, fine_to_coarse_tensor, device, fine_to_coarse, **kwargs):
        super().__init__()
        
        self.training_type = args.training_type

        # This selector now works with the new learner
        if self.training_type == "dual_embedding_mlp":
            self.prompt_learner = DualEmbeddingMLPLearner(args, fine_classnames, coarse_embeddings, clip_model, device, fine_to_coarse)
        elif self.training_type == "attentive_image": # Your new model
            self.prompt_learner = AttentiveImageCoarseLearner(args, fine_classnames, coarse_embeddings, clip_model, device, fine_to_coarse)
        # Add your other models here if needed
        # elif self.training_type == "contextual_mlp": ...
        else:
            raise ValueError(f"Unknown training_type for DualMLPCoOp: {self.training_type}")

        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)
        self.n_fine_cls = len(fine_classnames)

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))

        if self.training_type == "attentive_image":
            # --- Dynamic Path ---
            prompts = self.prompt_learner(image_features)
            tokenized = self.prompt_learner.tokenized_prompts.repeat(image.shape[0], 1)
            text_features = self.text_encoder(prompts, tokenized)
            text_features = text_features.view(image.shape[0], self.n_fine_cls, -1)
            
            image_features_norm = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
            
            logits = torch.einsum('bd,bcd->bc', image_features_norm, text_features_norm)
            
        else:
            # --- Static Path ---
            prompts = self.prompt_learner(self.fine_to_coarse_tensor)
            
            text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
            text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
            image_features_norm = image_features / image_features.norm(dim=-1, keepdim=True)
            
            logits = image_features_norm @ text_features_norm.t()

        return self.logit_scale.exp() * logits
# --- Universal Wrapper for all Dual MLP Models ---
# class DualMLPCoOp(nn.Module):
#     """
#     A single wrapper that can host any of the three new Dual MLP learners.
#     """
#     def __init__(self, args, clip_model, fine_classnames, coarse_classnames, coarse_embeddings, fine_to_coarse_tensor, device, fine_to_coarse, **kwargs):
#         super().__init__()
#         # Select the correct learner based on training_type
#         if args.training_type == "dual_embedding_mlp":
#             self.prompt_learner = DualEmbeddingMLPLearner(args, fine_classnames, coarse_embeddings, clip_model, device, fine_to_coarse)
#         elif args.training_type == "contextual_mlp":
#             self.prompt_learner = ContextualMLPLearner(args, fine_classnames, coarse_embeddings, clip_model, device)
#         elif args.training_type == "refined_memory_mlp":
#             self.prompt_learner = RefinedMemoryMLPLearner(args, fine_classnames, coarse_classnames, clip_model, device)
#         else:
#             raise ValueError(f"Unknown training_type for DualMLPCoOp: {args.training_type}")

#         self.image_encoder = clip_model.visual
#         self.text_encoder = TextEncoder(clip_model)
#         self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
#         self.dtype = clip_model.dtype
#         self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)

#     def forward(self, image):
#         image_features = self.image_encoder(image.type(self.dtype))
#         image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
#         prompts = self.prompt_learner(self.fine_to_coarse_tensor)
#         text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
#         text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
#         return self.logit_scale.exp() * image_features @ text_features.t()

# ====================================================================================
# === NEW MODEL: Image-Guided Coarse Prompt Generation (ADD TO models.py) ============
# ====================================================================================

class ImageGuidedCoarseMLP_depr(nn.Module):
    """
    Implements the novel idea of creating an image-guided "mixed" coarse prompt.
    The final prompt is a concatenation of three parts:
    1. A class-conditional coarse prefix (from DualEmbeddingMLP).
    2. A class-conditional fine context (from DualEmbeddingMLP).
    3. A new instance-conditional mixed coarse context, generated via a
       similarity-based attention mechanism between image features and all
       possible coarse class concepts.
    """
    def __init__(self, args, clip_model, fine_classnames, coarse_classnames, coarse_embeddings, fine_to_coarse_tensor, device, **kwargs):
        super().__init__()
        # --- Standard Boilerplate ---
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.n_cls = len(fine_classnames)
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)

        # if not hasattr(self.image_encoder, 'forward_patches'):
        #     raise AttributeError("The CLIP VisionTransformer must have a 'forward_patches' method for this model.")

        # --- Define All Model Components ---
        ctx_dim = clip_model.ln_final.weight.shape[0]
        # vision_ctx_dim = clip_model.visual.class_embedding.shape[0]
        vision_ctx_dim = clip_model.visual.output_dim
        
        

        # --- Part 1: Class-Conditional Components (from DualEmbeddingMLP) ---
        self.coarse_n_ctx = getattr(args, 'coarse_n_ctx', 8)
        self.fine_n_ctx = args.n_ctx
        self.coarse_mlp = nn.Sequential(
            nn.Linear(ctx_dim, ctx_dim // 8), nn.ReLU(),
            nn.Linear(ctx_dim // 8, self.coarse_n_ctx * ctx_dim)
        )
        self.fine_mlp = nn.Sequential(
            nn.Linear(ctx_dim, ctx_dim // 8), nn.ReLU(),
            nn.Linear(ctx_dim // 8, self.fine_n_ctx * ctx_dim)
        )
        self.coarse_embeddings = coarse_embeddings.to(device)
        with torch.no_grad():
            fine_prompts = [f"a photo of a {name.replace('_', ' ')}." for name in fine_classnames]
            self.fine_embeddings = clip_model.encode_text(clip.tokenize(fine_prompts).to(device)).type(self.dtype)

        # --- Part 2: Instance-Conditional Components (Your New Idea) ---
        self.mixed_n_ctx = self.coarse_n_ctx # The mixed prompt will have the same length as the coarse prompt
        
        # This meta-net creates the "image signature" from averaged patch features.
        # It must project from the vision dimension (768) to the text dimension (512).
        self.meta_net = nn.Sequential(
            nn.Linear(vision_ctx_dim, vision_ctx_dim * 2),
            nn.ReLU(),
            nn.Linear(vision_ctx_dim * 2, ctx_dim)
        )

        # --- Part 3: Prompt Assembly Buffers ---
        # The total context length is now the sum of all three parts.
        total_ctx_len = self.coarse_n_ctx + self.fine_n_ctx + self.mixed_n_ctx
        prompt_prefix = " ".join(["X"] * total_ctx_len)
        prompts = [prompt_prefix + " " + name.replace("_", " ") + "." for name in fine_classnames]
        self.tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(self.tokenized_prompts).type(self.dtype)
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + total_ctx_len:, :])

    def generate_prompts(self, image_patch_features):
        b = image_patch_features.shape[0] # Current batch size

        # --- Generate Class-Conditional Parts (for all N classes) ---
        # These are generated once and then broadcast to the batch dimension.
        coarse_ctx = self.coarse_mlp(self.coarse_embeddings[self.fine_to_coarse_tensor]).view(self.n_cls, self.coarse_n_ctx, -1)
        fine_ctx = self.fine_mlp(self.fine_embeddings).view(self.n_cls, self.fine_n_ctx, -1)

        # --- Generate Instance-Conditional Part (Your Core Idea) ---
        # a. Extract mid-level features. We average all patch features except the [CLS] token.
        print("*"*20)
        print("image features shape")
        avg_patch_features = image_patch_features # Shape: [b, 768]
        print("*"*20)
        
        # b. Create the "image signature" with the meta-net.
        image_signature = self.meta_net(avg_patch_features) # Shape: [b, 512]
        
        # image_signature = image_signature.unsqueeze(0)
        image_signature = image_signature.unsqueeze(1)
        
        # c. Calculate similarity of the signature to all coarse concepts.
        norm_sig = image_signature / image_signature.norm(dim=-1, keepdim=True)
        norm_coarse_embs = self.coarse_embeddings / self.coarse_embeddings.norm(dim=-1, keepdim=True)
        print("*"*20)
        print("norm coarse embeds", norm_coarse_embs.shape)
        print("norm sig shape",norm_sig.shape)
        print("*"*20)
        
        similarity_scores = norm_sig @ norm_coarse_embs.t() # Shape: [b, n_coarse_cls]

        # d. Convert similarities to softmax attention weights.
        attention_weights = torch.softmax(similarity_scores, dim=-1) # Shape: [b, n_coarse_cls]
        
        # e. Create the mixed coarse prompt via a weighted sum.
        # First, generate all possible coarse contexts (e.g., for "dog", "cat", "vehicle"...).
        all_coarse_ctxs = self.coarse_mlp(self.coarse_embeddings).view(len(self.coarse_embeddings), -1) # Shape: [n_coarse_cls, L*D]
        
        # Then, perform the weighted sum using the image-specific attention weights.
        # This is a batched matrix multiplication: [b, n_coarse_cls] @ [n_coarse_cls, L*D] -> [b, L*D]
        mixed_ctx_flat = attention_weights @ all_coarse_ctxs
        mixed_ctx = mixed_ctx_flat.view(self.mixed_n_ctx, -1) # Shape: [b, mixed_n_ctx, 512]
        
        # --- Assemble Final Prompts by broadcasting all components ---
        print("*"*20)
        print("coarse ctx shape", coarse_ctx.shape)
        print("fine ctx shape", fine_ctx.shape)
        print("mixed ctx shape", mixed_ctx.shape)
        
        print("*"*20)
        
        # coarse_ctx = coarse_ctx.unsqueeze(0).expand(b, -1, -1, -1)
        # fine_ctx = fine_ctx.unsqueeze(0).expand(b, -1, -1, -1)
        # mixed_ctx = mixed_ctx.unsqueeze(1).expand(-1, self.n_cls, -1, -1)
        
        # prefix = self.token_prefix.unsqueeze(0).expand(b, -1, -1, -1)
        # suffix = self.token_suffix.unsqueeze(0).expand(b, -1, -1, -1)
        
        
        coarse_ctx = coarse_ctx.unsqueeze(0)
        fine_ctx = fine_ctx.unsqueeze(0)
        mixed_ctx = mixed_ctx.unsqueeze(1)
        
        prefix = self.token_prefix.unsqueeze(0)
        suffix = self.token_suffix.unsqueeze(0)

        # The final prompt has three dynamic parts.
        prompts = torch.cat([prefix, coarse_ctx, fine_ctx, mixed_ctx, suffix], dim=2)
        return prompts
        # Reshape for the text encoder.
        # return prompts.view(b * self.n_cls, -1, self.fine_mlp[0].in_features)

    # def forward(self, image):
    #     b = image.shape[0]
        
    #     # 1. Get image patch features from the specified intermediate layer.
    #     image_patch_features = self.image_encoder.forward_patches(image.type(self.dtype))
        
    #     # 2. Generate the full, dynamic prompts.
    #     prompts = self.generate_prompts(image_patch_features)
        
    #     # 3. Prepare tokenized prompts for the text encoder.
    #     tokenized = self.tokenized_prompts.repeat(b, 1)
        
    #     # 4. Encode the text features.
    #     text_features = self.text_encoder(prompts, tokenized)
    #     text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    #     text_features = text_features.view(b, self.n_cls, -1)

    #     # 5. Get the global image feature and project it to the text space for comparison.
    #     image_feature_global = image_patch_features[:, 0, :]
    #     image_feature_global = image_feature_global @ self.image_encoder.proj
    #     image_feature_global = image_feature_global / image_feature_global.norm(dim=-1, keepdim=True)
    #     image_feature_global = image_feature_global.unsqueeze(2)

    #     # 6. Compute final logits.
    #     logits = self.logit_scale.exp() * (text_features @ image_feature_global).squeeze(2)
    #     return logits
    
    def forward(self, image):
        b = image.shape[0]
        
        # 1. Get image patch features from the specified intermediate layer.
        # image_patch_features = self.image_encoder.forward_patches(image.type(self.dtype))
        image_patch_features = self.image_encoder(image.type(self.dtype))
        # image_features = self.image_encoder(image.type(self.dtype))
        image_patch_features = image_patch_features / image_patch_features.norm(dim=-1, keepdim=True)
        
        # 2. Generate the full, dynamic prompts.
        prompts = self.generate_prompts(image_patch_features)
        
        # 3. Prepare tokenized prompts for the text encoder.
        # tokenized = self.tokenized_prompts.repeat(b, 1)
        tokenized = self.tokenized_prompts
        print("*"*20)
        print("tok", tokenized.shape)
        print("*"*20)

                
        # 4. Encode the text features.
        text_features = self.text_encoder(prompts, tokenized)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        # text_features = text_features.view(b, self.n_cls, -1)

        # 5. Get the global image feature and project it to the text space for comparison.
        # image_feature_global = image_patch_features[:, 0, :]
        image_feature_global = image_patch_features
        
        
        image_feature_global = image_feature_global @ self.image_encoder.proj
        image_feature_global = image_feature_global / image_feature_global.norm(dim=-1, keepdim=True)
        # image_feature_global = image_feature_global.unsqueeze(2)

        # 6. Compute final logits.
        # logits = self.logit_scale.exp() * (text_features @ image_feature_global).squeeze(2)
        logits = self.logit_scale.exp() * (text_features @ image_feature_global)
        
        return logits
    
    
class ImageGuidedCoarseMLP_(nn.Module):
    """
    Implements the novel idea of creating an image-guided "mixed" coarse prompt.
    The final prompt is a concatenation of three parts:
    1. A class-conditional coarse prefix (from DualEmbeddingMLP).
    2. A class-conditional fine context (from DualEmbeddingMLP).
    3. A new instance-conditional mixed coarse context, generated via a
       similarity-based attention mechanism between image features and all
       possible coarse class concepts.
    """
    def __init__(self, args, clip_model, fine_classnames, coarse_classnames, coarse_embeddings, fine_to_coarse_tensor, device, **kwargs):
        super().__init__()
        # --- Standard Boilerplate ---
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.n_cls = len(fine_classnames)
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)

        # if not hasattr(self.image_encoder, 'forward_patches'):
        #     raise AttributeError("The CLIP VisionTransformer must have a 'forward_patches' method for this model.")

        # --- Define All Model Components ---
        ctx_dim = clip_model.ln_final.weight.shape[0]
        vision_ctx_dim = clip_model.visual.output_dim
        
        

        # --- Part 1: Class-Conditional Components (from DualEmbeddingMLP) ---
        self.coarse_n_ctx = getattr(args, 'coarse_n_ctx', 8)
        self.fine_n_ctx = args.n_ctx
        self.coarse_mlp = nn.Sequential(
            nn.Linear(ctx_dim, ctx_dim // 8), nn.ReLU(),
            nn.Linear(ctx_dim // 8, self.coarse_n_ctx * ctx_dim)
        )
        self.fine_mlp = nn.Sequential(
            nn.Linear(ctx_dim, ctx_dim // 8), nn.ReLU(),
            nn.Linear(ctx_dim // 8, self.fine_n_ctx * ctx_dim)
        )
        self.coarse_embeddings = coarse_embeddings.to(device)
        with torch.no_grad():
            fine_prompts = [f"a photo of a {name.replace('_', ' ')}." for name in fine_classnames]
            self.fine_embeddings = clip_model.encode_text(clip.tokenize(fine_prompts).to(device)).type(self.dtype)

        # --- Part 2: Instance-Conditional Components (Your New Idea) ---
        self.mixed_n_ctx = self.coarse_n_ctx # The mixed prompt will have the same length as the coarse prompt
        
        # This meta-net creates the "image signature" from averaged patch features.
        # It must project from the vision dimension (768) to the text dimension (512).
        self.meta_net = nn.Sequential(
            nn.Linear(vision_ctx_dim, vision_ctx_dim * 2),
            nn.ReLU(),
            nn.Linear(vision_ctx_dim * 2, ctx_dim)
        )

        # --- Part 3: Prompt Assembly Buffers ---
        # The total context length is now the sum of all three parts.
        total_ctx_len = self.coarse_n_ctx + self.fine_n_ctx + self.mixed_n_ctx
        prompt_prefix = " ".join(["X"] * total_ctx_len)
        prompts = [prompt_prefix + " " + name.replace("_", " ") + "." for name in fine_classnames]
        self.tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(self.tokenized_prompts).type(self.dtype)
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + total_ctx_len:, :])

    def generate_prompts(self, image_patch_features):
        
        coarse_ctx = self.coarse_mlp(self.coarse_embeddings[self.fine_to_coarse_tensor]).view(self.n_cls, self.coarse_n_ctx, -1)
        fine_ctx = self.fine_mlp(self.fine_embeddings).view(self.n_cls, self.fine_n_ctx, -1)

        avg_patch_features = image_patch_features 
        
        # b. Create the "image signature" with the meta-net.
        image_signature = self.meta_net(avg_patch_features) 
        
        image_signature = image_signature.unsqueeze(1)
        
        norm_sig = image_signature / image_signature.norm(dim=-1, keepdim=True)
        norm_coarse_embs = self.coarse_embeddings / self.coarse_embeddings.norm(dim=-1, keepdim=True)
     
        
        similarity_scores = norm_sig @ norm_coarse_embs.t() 
        attention_weights = torch.softmax(similarity_scores, dim=-1) 
        
        all_coarse_ctxs = self.coarse_mlp(self.coarse_embeddings).view(len(self.coarse_embeddings), -1) 
        
        mixed_ctx_flat = attention_weights @ all_coarse_ctxs
        mixed_ctx = mixed_ctx_flat.view(self.mixed_n_ctx, -1) # Shape: [b, mixed_n_ctx, 512]
        
        # --- Assemble Final Prompts by broadcasting all components ---
    
        
        # coarse_ctx = coarse_ctx.unsqueeze(0).expand(b, -1, -1, -1)
        # fine_ctx = fine_ctx.unsqueeze(0).expand(b, -1, -1, -1)
        # mixed_ctx = mixed_ctx.unsqueeze(1).expand(-1, self.n_cls, -1, -1)
        
        # prefix = self.token_prefix.unsqueeze(0).expand(b, -1, -1, -1)
        # suffix = self.token_suffix.unsqueeze(0).expand(b, -1, -1, -1)
        
        
        coarse_ctx = coarse_ctx.unsqueeze(0)
        fine_ctx = fine_ctx.unsqueeze(0)
        mixed_ctx = mixed_ctx.unsqueeze(1)
        
        prefix = self.token_prefix.unsqueeze(0)
        suffix = self.token_suffix.unsqueeze(0)

        # The final prompt has three dynamic parts.
        prompts = torch.cat([prefix, coarse_ctx, fine_ctx, mixed_ctx, suffix], dim=2)
        return prompts
      
    def forward(self, image):
        
        image_patch_features = self.image_encoder(image.type(self.dtype))
        
        image_patch_features = image_patch_features / image_patch_features.norm(dim=-1, keepdim=True)
        
        prompts = self.generate_prompts(image_patch_features)
        
        tokenized = self.tokenized_prompts

        text_features = self.text_encoder(prompts, tokenized)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        image_feature_global = image_patch_features
        
        
        image_feature_global = image_feature_global @ self.image_encoder.proj
        image_feature_global = image_feature_global / image_feature_global.norm(dim=-1, keepdim=True)
        logits = self.logit_scale.exp() * (text_features @ image_feature_global)
        
        return logits
    
    
class ImageGuidedCoarseMLP(nn.Module):
    def __init__(self, args, clip_model, fine_classnames, coarse_classnames, coarse_embeddings, fine_to_coarse_tensor, device, **kwargs):
        super().__init__()
        # Standard Boilerplate
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.n_cls = len(fine_classnames)
        self.n_coarse = len(coarse_classnames)
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)
        
        # Define Model Components
        ctx_dim = clip_model.ln_final.weight.shape[0]
        self.ctx_dim = ctx_dim
        vision_ctx_dim = clip_model.visual.output_dim
        
        # Part 1: Class-Conditional Components
        self.coarse_n_ctx = getattr(args, 'coarse_n_ctx', 8)
        self.fine_n_ctx = args.n_ctx
        self.coarse_mlp = nn.Sequential(
            nn.Linear(ctx_dim, ctx_dim // 8), nn.ReLU(),
            nn.Linear(ctx_dim // 8, self.coarse_n_ctx * ctx_dim)
        )
        self.fine_mlp = nn.Sequential(
            nn.Linear(ctx_dim, ctx_dim // 8), nn.ReLU(),
            nn.Linear(ctx_dim // 8, self.fine_n_ctx * ctx_dim)
        )
        self.coarse_embeddings = coarse_embeddings.to(device)
        with torch.no_grad():
            fine_prompts = [f"a photo of a {name.replace('_', ' ')}." for name in fine_classnames]
            self.fine_embeddings = clip_model.encode_text(clip.tokenize(fine_prompts).to(device)).type(self.dtype)
        
        # Part 2: Instance-Conditional Components
        self.mixed_n_ctx = self.coarse_n_ctx
        self.meta_net = nn.Sequential(
            nn.Linear(vision_ctx_dim, vision_ctx_dim * 2),
            nn.ReLU(),
            nn.Linear(vision_ctx_dim * 2, ctx_dim)
        )
        
        # Part 3: Prompt Assembly Buffers
        total_ctx_len = self.coarse_n_ctx + self.fine_n_ctx + self.mixed_n_ctx
        prompt_prefix = " ".join(["X"] * total_ctx_len)
        prompts = [prompt_prefix + " " + name.replace("_", " ") + "." for name in fine_classnames]
        self.tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(self.tokenized_prompts).type(self.dtype)
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + total_ctx_len:, :])

    def generate_prompts(self, image_patch_features):
        batch_size = image_patch_features.shape[0]
        ctx_dim = self.coarse_embeddings.shape[-1]
        # Class-conditional contexts
        coarse_ctx = self.coarse_mlp(self.coarse_embeddings[self.fine_to_coarse_tensor]).view(self.n_cls, self.coarse_n_ctx, self.ctx_dim)
        fine_ctx = self.fine_mlp(self.fine_embeddings).view(self.n_cls, self.fine_n_ctx, ctx_dim)
        # Instance-conditional mixed context
        image_signature = self.meta_net(image_patch_features)  # [batch_size, ctx_dim]
        norm_sig = image_signature / image_signature.norm(dim=-1, keepdim=True)  # [batch_size, ctx_dim]
        norm_coarse_embs = self.coarse_embeddings / self.coarse_embeddings.norm(dim=-1, keepdim=True)  # [n_coarse, ctx_dim]
        similarity_scores = norm_sig @ norm_coarse_embs.t()  # [batch_size, n_coarse]
        attention_weights = torch.softmax(similarity_scores, dim=-1)  # [batch_size, n_coarse]
        all_coarse_ctxs = self.coarse_mlp(self.coarse_embeddings).view(self.n_coarse, self.coarse_n_ctx, ctx_dim)  # [n_coarse, coarse_n_ctx, ctx_dim]
        mixed_ctx = attention_weights.unsqueeze(1) @ all_coarse_ctxs  # [batch_size, 1, coarse_n_ctx, ctx_dim]
        mixed_ctx = mixed_ctx.expand(-1, self.n_cls, -1, -1)  # [batch_size, n_cls, coarse_n_ctx, ctx_dim]
        # Broadcast tensors
        coarse_ctx = coarse_ctx.unsqueeze(0).expand(batch_size, -1, -1, -1)  # [batch_size, n_cls, coarse_n_ctx, ctx_dim]
        fine_ctx = fine_ctx.unsqueeze(0).expand(batch_size, -1, -1, -1)  # [batch_size, n_cls, fine_n_ctx, ctx_dim]
        prefix = self.token_prefix.unsqueeze(0).expand(batch_size, -1, -1, -1)  # [batch_size, n_cls, 1, ctx_dim]
        suffix = self.token_suffix.unsqueeze(0).expand(batch_size, -1, -1, -1)  # [batch_size, n_cls, name_len + 1, ctx_dim]
        # Concatenate prompts
        prompts = torch.cat([prefix, coarse_ctx, fine_ctx, mixed_ctx, suffix], dim=2)  # [batch_size, n_cls, n_tkn, ctx_dim]
        return prompts

    def forward(self, image):
        image_patch_features = self.image_encoder(image.type(self.dtype))  # [batch_size, vis_dim]
        image_patch_features = image_patch_features / image_patch_features.norm(dim=-1, keepdim=True)
        prompts = self.generate_prompts(image_patch_features)  # [batch_size, n_cls, n_tkn, ctx_dim]
        tokenized = self.tokenized_prompts  # [n_cls, token_len]
        text_features = self.text_encoder(prompts, tokenized)  # [batch_size, n_cls, ctx_dim]
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        image_feature_global = image_patch_features @ self.image_encoder.proj  # [batch_size, ctx_dim]
        image_feature_global = image_feature_global / image_feature_global.norm(dim=-1, keepdim=True)
        logits = self.logit_scale.exp() * (text_features @ image_feature_global.unsqueeze(-1)).squeeze(-1)  # [batch_size, n_cls]
        return logits

# ====================================================================================
# === CORRECTED V2 MODEL: Image-Guided Coarse Prompt (CLS + Text Init) ===============
# ====================================================================================

class ImageGuidedCoarseMLPV2(nn.Module):
    """
    A second version of the ImageGuidedCoarseMLP with two key changes:
    1. The instance-conditional part is now guided by the intermediate [CLS] token
       feature, not the average of patch features.
    2. The MLPs are initialized to better mimic the identity function at the start
       by initializing their final layers' biases with pre-computed text embeddings.
    """
    def __init__(self, args, clip_model, fine_classnames, coarse_classnames, coarse_embeddings, fine_to_coarse_tensor, device, **kwargs):
        super().__init__()
        # --- Standard Boilerplate ---
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.n_cls = len(fine_classnames)
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)

        # if not hasattr(self.image_encoder, 'forward_patches'):
        #     raise AttributeError("The CLIP VisionTransformer must have a 'forward_patches' method for this model.")

        # --- Define All Model Components ---
        ctx_dim = clip_model.ln_final.weight.shape[0]
        vision_ctx_dim = clip_model.visual.class_embedding.shape[0]

        # =================================================================================
        # === CHANGE 1: HARDCODE CONTEXT LENGTHS TO 4 TO MATCH INITIALIZATION PHRASE ====
        # =================================================================================
        # This ensures the MLP output size matches the initialization vector size.
        self.coarse_n_ctx = 4
        self.fine_n_ctx = 4
        print(f"NOTE: For V2 model, coarse_n_ctx and fine_n_ctx are fixed to 4 for text initialization.")
        
        self.coarse_mlp = nn.Sequential(
            nn.Linear(ctx_dim, ctx_dim // 8), nn.ReLU(),
            nn.Linear(ctx_dim // 8, self.coarse_n_ctx * ctx_dim) # Now outputs 4*512=2048
        )
        self.fine_mlp = nn.Sequential(
            nn.Linear(ctx_dim, ctx_dim // 8), nn.ReLU(),
            nn.Linear(ctx_dim // 8, self.fine_n_ctx * ctx_dim) # Now outputs 4*512=2048
        )
        self.coarse_embeddings = coarse_embeddings.to(device)
        with torch.no_grad():
            fine_prompts = [f"a photo of a {name.replace('_', ' ')}." for name in fine_classnames]
            self.fine_embeddings = clip_model.encode_text(clip.tokenize(fine_prompts).to(device)).type(self.dtype)
            
        # --- Initialize MLPs with "a photo of a" ---
        with torch.no_grad():
            init_text = "a photo of a"
            init_prompt = clip.tokenize(init_text).to(device)
            embedding = clip_model.token_embedding(init_prompt).type(self.dtype)
            # The length is now correctly 4
            text_init_vectors = embedding[0, 1 : 1 + self.fine_n_ctx, :]
            text_init_vectors_flat = text_init_vectors.view(-1) # Shape is now 2048

            # The bias sizes are now also 2048, so this will work
            self.coarse_mlp[-1].bias.copy_(text_init_vectors_flat)
            self.fine_mlp[-1].bias.copy_(text_init_vectors_flat)
            print("Initialized coarse_mlp and fine_mlp final layer biases with text embeddings.")

        # --- Part 2: Instance-Conditional Components (Your New Idea) ---
        self.mixed_n_ctx = self.coarse_n_ctx # The mixed prompt will have length 4
        self.meta_net = nn.Sequential(
            nn.Linear(vision_ctx_dim, vision_ctx_dim * 2),
            nn.ReLU(),
            nn.Linear(vision_ctx_dim * 2, ctx_dim)
        )

        # --- Part 3: Prompt Assembly Buffers ---
        total_ctx_len = self.coarse_n_ctx + self.fine_n_ctx + self.mixed_n_ctx
        prompt_prefix = " ".join(["X"] * total_ctx_len)
        prompts = [prompt_prefix + " " + name.replace("_", " ") + "." for name in fine_classnames]
        self.tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(self.tokenized_prompts).type(self.dtype)
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + total_ctx_len:, :])

    def generate_prompts(self, image_patch_features):
        b = image_patch_features.shape[0]

        coarse_ctx = self.coarse_mlp(self.coarse_embeddings[self.fine_to_coarse_tensor]).view(self.n_cls, self.coarse_n_ctx, -1)
        fine_ctx = self.fine_mlp(self.fine_embeddings).view(self.n_cls, self.fine_n_ctx, -1)
        
        # Use the [CLS] token for the image signature
        cls_token_feature = image_patch_features[:, 0, :]
        image_signature = self.meta_net(cls_token_feature)
        
        norm_sig = image_signature / image_signature.norm(dim=-1, keepdim=True)
        norm_coarse_embs = self.coarse_embeddings / self.coarse_embeddings.norm(dim=-1, keepdim=True)
        similarity_scores = norm_sig @ norm_coarse_embs.t()

        attention_weights = torch.softmax(similarity_scores, dim=-1)
        
        all_coarse_ctxs = self.coarse_mlp(self.coarse_embeddings).view(len(self.coarse_embeddings), -1)
        
        mixed_ctx_flat = attention_weights @ all_coarse_ctxs
        mixed_ctx = mixed_ctx_flat.view(b, self.mixed_n_ctx, -1)
        
        coarse_ctx = coarse_ctx.unsqueeze(0).expand(b, -1, -1, -1)
        fine_ctx = fine_ctx.unsqueeze(0).expand(b, -1, -1, -1)
        mixed_ctx = mixed_ctx.unsqueeze(1).expand(-1, self.n_cls, -1, -1)
        
        prefix = self.token_prefix.unsqueeze(0).expand(b, -1, -1, -1)
        suffix = self.token_suffix.unsqueeze(0).expand(b, -1, -1, -1)

        prompts = torch.cat([prefix, coarse_ctx, fine_ctx, mixed_ctx, suffix], dim=2)
        
        return prompts.view(b * self.n_cls, -1, self.fine_mlp[0].in_features)

    def forward(self, image):
        b = image.shape[0]
        
        image_patch_features = self.image_encoder.forward_patches(image.type(self.dtype))
        
        prompts = self.generate_prompts(image_patch_features)
        
        tokenized = self.tokenized_prompts.repeat(b, 1)
        
        text_features = self.text_encoder(prompts, tokenized)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features = text_features.view(b, self.n_cls, -1)

        image_feature_global = image_patch_features[:, 0, :]
        image_feature_global = image_feature_global @ self.image_encoder.proj
        image_feature_global = image_feature_global / image_feature_global.norm(dim=-1, keepdim=True)
        image_feature_global = image_feature_global.unsqueeze(2)

        logits = self.logit_scale.exp() * (text_features @ image_feature_global).squeeze(2)
        return logits
    
 
# ====================================================================================
# === NEW MODEL V3: Image-Guided Model with Loss-Aware Forward Pass ==================
# ====================================================================================

class ImageGuidedCoarseMLPV3(nn.Module):
    """
    A third version of the ImageGuidedCoarseMLP. Its architecture is identical,
    but its forward pass is modified to return the necessary tensors (image features
    and text features) required for the advanced Image-Guided Contrastive Loss.
    """
    def __init__(self, args, clip_model, fine_classnames, coarse_classnames, coarse_embeddings, fine_to_coarse_tensor, device, **kwargs):
        super().__init__()
        # --- Standard Boilerplate and Component Definition (Identical to V1) ---
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.n_cls = len(fine_classnames)
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)

        if not hasattr(self.image_encoder, 'forward_patches'):
            raise AttributeError("The CLIP VisionTransformer must have a 'forward_patches' method for this model.")

        ctx_dim = clip_model.ln_final.weight.shape[0]
        vision_ctx_dim = clip_model.visual.class_embedding.shape[0]

        self.coarse_n_ctx = getattr(args, 'coarse_n_ctx', 8)
        self.fine_n_ctx = args.n_ctx
        self.coarse_mlp = nn.Sequential(nn.Linear(ctx_dim, ctx_dim // 8), nn.ReLU(), nn.Linear(ctx_dim // 8, self.coarse_n_ctx * ctx_dim))
        self.fine_mlp = nn.Sequential(nn.Linear(ctx_dim, ctx_dim // 8), nn.ReLU(), nn.Linear(ctx_dim // 8, self.fine_n_ctx * ctx_dim))
        self.coarse_embeddings = coarse_embeddings.to(device)
        with torch.no_grad():
            fine_prompts = [f"a photo of a {name.replace('_', ' ')}." for name in fine_classnames]
            self.fine_embeddings = clip_model.encode_text(clip.tokenize(fine_prompts).to(device)).type(self.dtype)

        self.mixed_n_ctx = self.coarse_n_ctx
        self.meta_net = nn.Sequential(nn.Linear(vision_ctx_dim, vision_ctx_dim * 2), nn.ReLU(), nn.Linear(vision_ctx_dim * 2, ctx_dim))

        total_ctx_len = self.coarse_n_ctx + self.fine_n_ctx + self.mixed_n_ctx
        prompt_prefix = " ".join(["X"] * total_ctx_len)
        prompts = [prompt_prefix + " " + name.replace("_", " ") + "." for name in fine_classnames]
        self.tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(self.tokenized_prompts).type(self.dtype)
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + total_ctx_len:, :])
        
        # We need the full matrix of text features for the contrastive loss, so we make it an attribute
        self.all_text_features = None

    def generate_prompts(self, image_patch_features):
        # This method is identical to V1
        b = image_patch_features.shape[0]
        coarse_ctx = self.coarse_mlp(self.coarse_embeddings[self.fine_to_coarse_tensor]).view(self.n_cls, self.coarse_n_ctx, -1)
        fine_ctx = self.fine_mlp(self.fine_embeddings).view(self.n_cls, self.fine_n_ctx, -1)
        avg_patch_features = image_patch_features[:, 1:, :].mean(dim=1)
        image_signature = self.meta_net(avg_patch_features)
        norm_sig = image_signature / image_signature.norm(dim=-1, keepdim=True)
        norm_coarse_embs = self.coarse_embeddings / self.coarse_embeddings.norm(dim=-1, keepdim=True)
        similarity_scores = norm_sig @ norm_coarse_embs.t()
        attention_weights = torch.softmax(similarity_scores, dim=-1)
        all_coarse_ctxs = self.coarse_mlp(self.coarse_embeddings).view(len(self.coarse_embeddings), -1)
        mixed_ctx_flat = attention_weights @ all_coarse_ctxs
        mixed_ctx = mixed_ctx_flat.view(b, self.mixed_n_ctx, -1)
        coarse_ctx = coarse_ctx.unsqueeze(0).expand(b, -1, -1, -1)
        fine_ctx = fine_ctx.unsqueeze(0).expand(b, -1, -1, -1)
        mixed_ctx = mixed_ctx.unsqueeze(1).expand(-1, self.n_cls, -1, -1)
        prefix = self.token_prefix.unsqueeze(0).expand(b, -1, -1, -1)
        suffix = self.token_suffix.unsqueeze(0).expand(b, -1, -1, -1)
        prompts = torch.cat([prefix, coarse_ctx, fine_ctx, mixed_ctx, suffix], dim=2)
        return prompts.view(b * self.n_cls, -1, self.fine_mlp[0].in_features)

    def forward(self, image):
        b = image.shape[0]
        image_patch_features = self.image_encoder.forward_patches(image.type(self.dtype))
        
        prompts = self.generate_prompts(image_patch_features)
        
        tokenized = self.tokenized_prompts.repeat(b, 1)
        
        text_features = self.text_encoder(prompts, tokenized)
        
        # =================================================================================
        # === CHANGE 1: MODIFY THE FORWARD PASS TO RETURN FEATURES FOR THE LOSS =========
        # =================================================================================
        # We need the un-normalized features for the contrastive loss calculation
        # And we need to reshape them differently
        
        # This will be used for the contrastive loss in the trainer
        # We keep all text features, not just the ones for this batch's images
        text_features_for_loss = text_features.view(b, self.n_cls, -1)

        # Normalize for the standard logit calculation
        text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features_norm.view(b, self.n_cls, -1)

        # Get the global image feature and project it
        image_feature_global = image_patch_features[:, 0, :]
        image_feature_projected = image_feature_global @ self.image_encoder.proj
        
        # This will be used for the contrastive loss in the trainer
        image_feature_for_loss = image_feature_projected
        
        # Normalize for the standard logit calculation
        image_feature_norm = image_feature_projected / image_feature_projected.norm(dim=-1, keepdim=True)
        image_feature_norm = image_feature_norm.unsqueeze(2)

        # Compute standard logits
        logits = self.logit_scale.exp() * (text_features_norm @ image_feature_norm).squeeze(2)
        
        # Return a tuple containing everything the trainer needs
        return logits, image_feature_for_loss, text_features_for_loss    
# ==============================================================================
# === ABLATION STUDY MODELS (ADD TO models.py) =================================
# ==============================================================================

# --- Ablation 1: Replacing MLP with a Linear Layer ---
class LinearGeneratorLearner(nn.Module):
    """
    Ablation of JointHierarchical. It tests the importance of the MLP's
    non-linearity by replacing it with a single nn.Linear layer.
    """
    def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device):
        super().__init__()
        self.n_fine_cls = len(fine_classnames)
        self.dtype = clip_model.dtype
        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        self.coarse_n_ctx = getattr(args, 'coarse_n_ctx', 8)
        self.fine_n_ctx = args.n_ctx
        print("Initialized Linear Generator Learner (Ablation 1).")

        # --- Part A: The Generator is now a simple Linear layer ---
        self.linear_generator = nn.Linear(self.ctx_dim, self.coarse_n_ctx * self.ctx_dim)
        self.coarse_embeddings = coarse_embeddings.to(device)
        
        # --- Part B: Shared Fine-Grained Context (same as JointHierarchical) ---
        fine_ctx_vectors = torch.empty(self.fine_n_ctx, self.ctx_dim, dtype=self.dtype)
        nn.init.normal_(fine_ctx_vectors, std=0.02)
        self.fine_ctx = nn.Parameter(fine_ctx_vectors)

        # --- Prompt Assembly Buffers (same as JointHierarchical) ---
        prompt_prefix = " ".join(["X"] * (self.coarse_n_ctx + self.fine_n_ctx))
        prompts = [prompt_prefix + " " + name.replace("_", " ") + "." for name in fine_classnames]
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(self.dtype)
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + self.coarse_n_ctx + self.fine_n_ctx:, :])
        self.tokenized_prompts = tokenized_prompts

    def forward(self, fine_to_coarse_map):
        coarse_prefix_ctx = self.linear_generator(self.coarse_embeddings[fine_to_coarse_map]).view(self.n_fine_cls, self.coarse_n_ctx, -1)
        fine_ctx = self.fine_ctx.unsqueeze(0).expand(self.n_fine_cls, -1, -1)
        return torch.cat([self.token_prefix, coarse_prefix_ctx, fine_ctx, self.token_suffix], dim=1)


# --- Ablation 2: Appending the Coarse Context instead of Prepending ---
class AppendCoarseLearner(nn.Module):
    """
    Ablation of JointHierarchical. It tests the importance of prompt order
    by appending the coarse-grained context after the class name, instead of
    prepending it. Structure: [V_fine] [Class] [V_coarse]
    """
    def __init__(self, args, fine_classnames, coarse_embeddings, clip_model, device):
        super().__init__()
        self.n_fine_cls = len(fine_classnames)
        self.dtype = clip_model.dtype
        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        self.coarse_n_ctx = getattr(args, 'coarse_n_ctx', 8)
        self.fine_n_ctx = args.n_ctx
        print("Initialized Append Coarse Learner (Ablation 2).")

        # --- Learnable components are the same as JointHierarchical ---
        self.coarse_mlp = nn.Sequential(
            nn.Linear(self.ctx_dim, self.ctx_dim // 8), nn.ReLU(),
            nn.Linear(self.ctx_dim // 8, self.coarse_n_ctx * self.ctx_dim)
        )
        self.coarse_embeddings = coarse_embeddings.to(device)
        fine_ctx_vectors = torch.empty(self.fine_n_ctx, self.ctx_dim, dtype=self.dtype)
        nn.init.normal_(fine_ctx_vectors, std=0.02)
        self.fine_ctx = nn.Parameter(fine_ctx_vectors)

        # --- Prompt Assembly Buffers must be re-created for the new order ---
        fine_prefix_text = " ".join(["X"] * self.fine_n_ctx)
        coarse_suffix_text = " ".join(["X"] * self.coarse_n_ctx)
        prompts = [f"{fine_prefix_text} {name.replace('_', ' ')}. {coarse_suffix_text}" for name in fine_classnames]
        
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(self.dtype)
        
        self.register_buffer("token_prefix", embedding[:, :1, :]) # SOS token
        self.register_buffer("token_middle", embedding[:, 1 + self.fine_n_ctx : -self.coarse_n_ctx, :]) # Class name + punctuation
        self.register_buffer("token_suffix", embedding[:, -self.coarse_n_ctx:, :]) # Placeholder for coarse context (just EOS)
        self.tokenized_prompts = tokenized_prompts
        
    def forward(self, fine_to_coarse_map):
        coarse_suffix_ctx = self.coarse_mlp(self.coarse_embeddings[fine_to_coarse_map]).view(self.n_fine_cls, self.coarse_n_ctx, -1)
        fine_prefix_ctx = self.fine_ctx.unsqueeze(0).expand(self.n_fine_cls, -1, -1)
        return torch.cat([self.token_prefix, fine_prefix_ctx, self.token_middle, coarse_suffix_ctx], dim=1)


# --- Ablation 3: Using a Generic Phrase as MLP Input ---
class GenericInputMLPLearner(nn.Module):
    """
    Ablation of JointHierarchical. Tests if a generic, non-class-specific phrase
    can be used to generate a useful prefix. Structure: [V_generic] [Coarse Class Name] [V_fine] [Fine Class Name]
    """
    def __init__(self, args, fine_classnames, coarse_classnames, clip_model, device):
        super().__init__()
        self.n_fine_cls = len(fine_classnames)
        self.dtype = clip_model.dtype
        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        self.generic_n_ctx = getattr(args, 'coarse_n_ctx', 8) # Re-use for generic prefix length
        self.fine_n_ctx = args.n_ctx
        print("Initialized Generic Input MLP Learner (Ablation 3).")

        # --- Part A: MLP takes a generic, static embedding as input ---
        self.mlp = nn.Sequential(
            nn.Linear(self.ctx_dim, self.ctx_dim // 8), nn.ReLU(),
            nn.Linear(self.ctx_dim // 8, self.generic_n_ctx * self.ctx_dim)
        )
        with torch.no_grad():
            base_prompt = "a photo of a"
            base_emb = clip_model.encode_text(clip.tokenize(base_prompt).to(device)).type(self.dtype)
            self.register_buffer("base_embedding", base_emb)

        # --- Part B: Shared fine-grained context is still learnable ---
        fine_ctx_vectors = torch.empty(self.fine_n_ctx, self.ctx_dim, dtype=self.dtype)
        nn.init.normal_(fine_ctx_vectors, std=0.02)
        self.fine_ctx = nn.Parameter(fine_ctx_vectors)

        # --- Part C: Prompt Assembly Buffers for the complex new structure ---
        generic_prefix = " ".join(["X"] * self.generic_n_ctx)
        fine_prefix = " ".join(["X"] * self.fine_n_ctx)
        # We need the fine_to_coarse_map for assembly
        fine_to_coarse_map = {i: v.item() for i, v in enumerate(torch.load("fine_to_coarse_tensor.pt"))} # You'll need to save this tensor
        
        prompts = [f"{generic_prefix} {coarse_classnames[fine_to_coarse_map[i]]} {fine_prefix} {name.replace('_', ' ')}." 
                   for i, name in enumerate(fine_classnames)]
        
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(self.dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_middle1", embedding[:, 1+self.generic_n_ctx:2+self.generic_n_ctx, :]) # Coarse name
        self.register_buffer("token_middle2", embedding[:, 2+self.generic_n_ctx+self.fine_n_ctx:, :]) # Fine name + EOS
        self.tokenized_prompts = tokenized_prompts

    def forward(self, fine_to_coarse_map):
        generic_prefix_ctx = self.mlp(self.base_embedding).view(1, self.generic_n_ctx, -1).expand(self.n_fine_cls, -1, -1)
        fine_ctx = self.fine_ctx.unsqueeze(0).expand(self.n_fine_cls, -1, -1)
        return torch.cat([self.token_prefix, generic_prefix_ctx, self.token_middle1, fine_ctx, self.token_middle2], dim=1)


# --- Ablation 4: Using a Learnable Memory Vector as MLP Input ---
class MemoryInputMLPLearner(nn.Module):
    """
    Ablation of JointHierarchical. Tests if the model can learn its own optimal
    coarse-class representations instead of using CLIP's.
    """
    def __init__(self, args, fine_classnames, coarse_classnames, clip_model, device):
        super().__init__()
        self.n_fine_cls = len(fine_classnames)
        n_coarse_cls = len(coarse_classnames)
        self.dtype = clip_model.dtype
        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        self.coarse_n_ctx = getattr(args, 'coarse_n_ctx', 8)
        self.fine_n_ctx = args.n_ctx
        print("Initialized Memory Input MLP Learner (Ablation 4).")

        # --- Part A: A learnable memory bank for coarse classes ---
        self.coarse_class_memory = nn.Parameter(torch.randn(n_coarse_cls, self.ctx_dim))
        nn.init.normal_(self.coarse_class_memory, std=0.02)
        
        self.coarse_mlp = nn.Sequential(
            nn.Linear(self.ctx_dim, self.ctx_dim // 8), nn.ReLU(),
            nn.Linear(self.ctx_dim // 8, self.coarse_n_ctx * self.ctx_dim)
        )
        
        # --- Part B: Shared Fine-Grained Context (same as JointHierarchical) ---
        fine_ctx_vectors = torch.empty(self.fine_n_ctx, self.ctx_dim, dtype=self.dtype)
        nn.init.normal_(fine_ctx_vectors, std=0.02)
        self.fine_ctx = nn.Parameter(fine_ctx_vectors)

        # --- Prompt Assembly Buffers (same as JointHierarchical) ---
        prompt_prefix = " ".join(["X"] * (self.coarse_n_ctx + self.fine_n_ctx))
        prompts = [prompt_prefix + " " + name.replace("_", " ") + "." for name in fine_classnames]
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(self.dtype)
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + self.coarse_n_ctx + self.fine_n_ctx:, :])
        self.tokenized_prompts = tokenized_prompts
        
    def forward(self, fine_to_coarse_map):
        coarse_prefix_ctx = self.coarse_mlp(self.coarse_class_memory[fine_to_coarse_map]).view(self.n_fine_cls, self.coarse_n_ctx, -1)
        fine_ctx = self.fine_ctx.unsqueeze(0).expand(self.n_fine_cls, -1, -1)
        return torch.cat([self.token_prefix, coarse_prefix_ctx, fine_ctx, self.token_suffix], dim=1)


# --- Universal Wrapper for all Ablation Models ---
class AblationCoOp(nn.Module):
    """ A single wrapper for all four ablation study models. """
    def __init__(self, args, clip_model, fine_classnames, coarse_classnames, coarse_embeddings, fine_to_coarse_tensor, device, **kwargs):
        super().__init__()
        # Select the correct learner based on training_type
        if args.training_type == "linear_generator":
            self.prompt_learner = LinearGeneratorLearner(args, fine_classnames, coarse_embeddings, clip_model, device)
        elif args.training_type == "append_coarse":
            self.prompt_learner = AppendCoarseLearner(args, fine_classnames, coarse_embeddings, clip_model, device)
        elif args.training_type == "generic_input_mlp":
            # This is a bit of a hack to pass the map to the learner's __init__ for tokenizing.
            # In a real-world scenario, you might pass the tensor directly.
            torch.save(fine_to_coarse_tensor, "fine_to_coarse_tensor.pt") 
            self.prompt_learner = GenericInputMLPLearner(args, fine_classnames, coarse_classnames, clip_model, device)
        elif args.training_type == "memory_input_mlp":
            self.prompt_learner = MemoryInputMLPLearner(args, fine_classnames, coarse_classnames, clip_model, device)
        else:
            raise ValueError(f"Unknown training_type for AblationCoOp: {args.training_type}")

        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dtype = clip_model.dtype
        self.fine_to_coarse_tensor = fine_to_coarse_tensor.to(device)

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        prompts = self.prompt_learner(self.fine_to_coarse_tensor)
        text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return self.logit_scale.exp() * image_features @ text_features.t()