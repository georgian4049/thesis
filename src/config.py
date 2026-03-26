"""
Handles argument parsing and loading of the YAML configuration file.
"""
import argparse
from html import parser
import yaml
from pathlib import Path

def get_args_parser():
    """Defines the command-line arguments for the experiment."""
    parser = argparse.ArgumentParser("Extensive Prompt Learning", add_help=False)
    
    # --- Main Control ---
    parser.add_argument("--config", default="config.yaml", type=str, 
                        help="Path to the YAML configuration file.")
    
    # --- Experiment Overrides ---
    # This list should be kept in sync with the model registry in trainer.py
    parser.add_argument("--training_type", type=str, 
                        choices=["coop", "hierarchical_concat", "separate_losses", "fine_context",
                                 "cross_attention", "coarse_gated", "additive_refinement", 
                                 "dynamic_mlp", "deeper_mlp", "hybrid_mlp", "rich_input_mlp",
                                 # Add the new model names to the choices
                                 "two_stage_hierarchical", "joint_hierarchical", "hierarchical_gating",
                                 "rich_input_hierarchical",
                            "transformer_hierarchical",
                            "cross_attention_hierarchical",
                             "dual_embedding_mlp",
                            "contextual_mlp",
                            "refined_memory_mlp"],
                        help="Override training type from config.")
    parser.add_argument("--dataset", type=str, help="Override dataset from config.")
    parser.add_argument("--instance_n_ctx", type=int, default=4, 
                    help="Number of context tokens for the instance-specific prompt part.")
    
    parser.add_argument("--image_feature_layer", type=int, default=11,
                    help="Index of the ViT layer to extract patch features from (e.g., 7 for mid-level).")

    parser.add_argument("--use_contrastive_loss", action="store_true",
                        help="If set, adds the Image-Guided Hierarchical Contrastive loss component.")

    parser.add_argument("--contrastive_lambda", type=float, default=0.5,
                        help="The weight for the contrastive loss component.")

    
    
# In get_args_parser function inside config.py
    parser.add_argument("--coop_checkpoint", type=str, default="", 
                    help="Path to the pre-trained CoOp model checkpoint for post-hoc refinement.")
    # --- Hyperparameter Overrides ---
    parser.add_argument("--batch_size", type=int, help="Override batch size from config.")
    parser.add_argument("--epochs", type=int, help="Override epochs from config.")
    parser.add_argument("--lr", type=float, help="Override learning rate from config.")
    parser.add_argument("--shots_per_class", type=int, help="Override shots per class from config.")
    parser.add_argument("--early_stopping_patience", type=int, help="Override patience for early stopping.")
    parser.add_argument("--early_stopping_delta", type=float, help="Override minimum delta for early stopping.")

    # =================================================================================
    # === FIX: ADD THE MISSING ARGUMENTS HERE =========================================
    # =================================================================================
    # This argument is required for the 'two_stage_hierarchical' model.
    parser.add_argument("--stage1_epochs", type=int, default=100, 
                        help="Number of epochs for stage 1 training in two-stage models.")
    
    # This argument is used by the new hierarchical models to define the length of the MLP-generated prefix.
    parser.add_argument("--coarse_n_ctx", type=int, default=8, 
                        help="Number of context tokens for the hierarchical prefix.")
    
    return parser

def load_config_and_update_args(args):
    """
    Loads a YAML config file and updates the args namespace.
    Command-line arguments take precedence over YAML values.
    """
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create a config_args namespace to hold values from YAML
    config_args = argparse.Namespace(**config['hyperparameters'], **config['model_config'])
    
    # Get the dictionary of the initial args
    args_dict = vars(args)
    
    # Update the initial args with YAML values ONLY if they were not specified on the command line
    for key, value in vars(config_args).items():
        if key not in args_dict or args_dict[key] is None:
            args_dict[key] = value

    # Add experiment lists and data root from the config to the args
    args.data_root = Path(config['data_root'])
    args.datasets_to_run = config['experiments']['datasets']
    args.training_types_to_run = config['experiments']['training_types']
    
    # Manually handle the new arguments if they are in the yaml, but not yet in args
    if 'stage1_epochs' not in args_dict or args_dict['stage1_epochs'] is None:
        args.stage1_epochs = config.get('hyperparameters', {}).get('stage1_epochs', 100)
    
    if 'coarse_n_ctx' not in args_dict or args_dict['coarse_n_ctx'] is None:
        args.coarse_n_ctx = config.get('model_config', {}).get('coarse_n_ctx', 8)

    return args