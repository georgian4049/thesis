# main.py
"""
Main entry point for running the prompt learning experiments.

This script orchestrates the entire process:
1. Parses command-line arguments and loads the YAML configuration.
2. Iterates through the specified datasets and training types.
3. For each combination, it loads the data, creates few-shot subsets.
4. Calls the training engine (`run_experiment`) to perform training and evaluation.
5. Logs all results to a CSV file.
"""
import argparse
import traceback
from datetime import datetime

import pandas as pd
import torch
import torchvision.transforms as transforms

# Import the modularized functions
from config import get_args_parser, load_config_and_update_args
from data_utils import get_dataset_and_mappings, create_few_shot_subset
from trainer import run_experiment

def main(args):
    """Main function to set up and run the experiments."""
    # 1. Load configuration and update args
    args = load_config_and_update_args(args)
    
    # 2. Generate a unique filename for this entire experimental run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_filename = f"big_mlp_img_condn_{args.lr}_{args.batch_size}_{timestamp}.csv"
    results_log = []
    
    # 3. Get the lists of experiments to run
    datasets_to_run = [args.dataset] if args.dataset else args.datasets_to_run
    training_types_to_run = [args.training_type] if args.training_type else args.training_types_to_run

    # --- Main Experiment Loop ---
    for dataset_name in datasets_to_run:
        # Define transforms
        preprocess = {
            'train': transforms.Compose([
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
            ]),
            'test': transforms.Compose([
                transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
            ])
        }

        # Load dataset once
        try:
            full_train_dataset, test_dataset, fine_names, coarse_names, fine_to_coarse_map, fine_to_coarse = \
                get_dataset_and_mappings(dataset_name, preprocess, args.data_root)
            train_dataset = create_few_shot_subset(full_train_dataset, args.shots_per_class)
            fine_to_coarse_tensor = torch.LongTensor(list(fine_to_coarse_map.values()))
            print("fine to coarse tensor", fine_to_coarse_tensor)
            print("fine to coarse map", fine_to_coarse_map)
            
        except Exception as e:
            print(f"Failed to load dataset {dataset_name}. Skipping.")
            traceback.print_exc()
            continue

        for training_type in training_types_to_run:
            # Create a fresh copy of args for this specific run
            run_args = argparse.Namespace(**vars(args))
            run_args.dataset = dataset_name
            run_args.training_type = training_type
            
            print("\n" + "="*80)
            print(f"STARTING EXPERIMENT: Dataset={run_args.dataset}, Type={run_args.training_type}, Shots={run_args.shots_per_class}")
            print("="*80)

            try:
                if run_args.training_type in ["instance_conditioned_dual_embedding_mlp", "instance_conditioned_dual_embedding_mlp_v2", "instance_conditioned_dual_embedding_mlp_v3"]:
                    for i in [11]:

                        summary = run_experiment(
                            run_args, train_dataset, test_dataset, fine_names,
                            coarse_names, fine_to_coarse_tensor, i, fine_to_coarse
                        )
                        results_log.append(summary)
                else:
                    # for _lr in [0.0001, 0.001]:
                    #     for _batch_size in [128, 64, 32]:
                    # run_args.batch_size = _batch_size
                    # run_args.lr = _lr
                    summary = run_experiment(
                            run_args, train_dataset, test_dataset, fine_names,
                            coarse_names, fine_to_coarse_tensor, None, fine_to_coarse
                        )
                    
                    if summary:
                        results_log.append(summary)
            except Exception:
                print(f"FATAL ERROR running experiment for {dataset_name}-{training_type}.")
                traceback.print_exc()
            
            # Save intermediate results
            if results_log:
                pd.DataFrame(results_log).to_csv(report_filename, index=False)
                print(f"\nIntermediate results saved to {report_filename}")

    # --- Final Reporting ---
    print("\n" + "="*80)
    print("ALL EXPERIMENTS FINISHED")
    print("="*80)
    
    if results_log:
        df_final = pd.DataFrame(results_log)
        print("Final Results Summary:")
        print(df_final.to_string())
    else:
        print("No experiments were completed successfully.")

if __name__ == "__main__":
    parser = get_args_parser()
    args = parser.parse_args()
    main(args)