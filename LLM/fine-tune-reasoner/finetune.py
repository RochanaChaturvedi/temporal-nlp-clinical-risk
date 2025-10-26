import os
import argparse
import torch, gc
# or from transformers import AdamW depending on your version
from torch.optim import AdamW
import torch.nn as nn
import numpy as np
import random
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
from accelerate import Accelerator
from peft import LoraConfig, get_peft_model
from configs import *
from datasets import Dataset
from dataset_utils import load_data
from evaluation import test_model  # assumes you have a separate evaluation file

def set_seed(seed: int):
    random.seed(seed)  # Set Python random seed
    np.random.seed(seed)  # Set NumPy random seed
    torch.manual_seed(seed)  # Set PyTorch random seed for CPU
    torch.cuda.manual_seed(seed)  # Set PyTorch random seed for the current GPU
    torch.cuda.manual_seed_all(seed)  # Set PyTorch random seed for all GPUs
    torch.backends.cudnn.deterministic = True  # Make CUDA deterministic (slower)
    torch.backends.cudnn.benchmark = False  # Disable benchmark for reproducibility

def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune LLaMA-3 for solution verification")
    parser.add_argument("--data_path", type=str, default=datapath)
    parser.add_argument("--model_id", type=str,
                        default=config['modelpath'])#2-1b")
    parser.add_argument("--output_dir", type=str,
                        default=outpath)
    parser.add_argument("--test_size", type=float, default=config['test_size'])
    parser.add_argument("--batch_size", type=int, default=config['batch_size'])
    parser.add_argument("--epochs", type=int, default=config['epochs'])
    parser.add_argument("--learning_rate", type=float, default=config['learning_rate'])
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--logging_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=config['SEED'])

    # LoRA parameters
    parser.add_argument("--r", type=int, default=8, help="LoRA parameter r")
    parser.add_argument("--lora_alpha", type=int,
                        default=16, help="LoRA parameter alpha")
    parser.add_argument("--lora_dropout", type=float,
                        default=0.1, help="LoRA dropout rate")
    return parser.parse_args()

def tokenize_function(example, tokenizer, device):
    input_text = example['prompt']
    output_text = [" " + o + tokenizer.eos_token for o in example['labels']]
    full_text_sequence = [i + o for (i, o) in zip(input_text, output_text)]
    input_ids = tokenizer(full_text_sequence, padding=True, return_tensors="pt",
                          add_special_tokens=False).to(device)["input_ids"]
    labels = tokenizer(output_text, padding="max_length",
                       max_length=input_ids.shape[1], return_tensors="pt", add_special_tokens=False).to(device)["input_ids"]
    labels = torch.where(labels != tokenizer.pad_token_id, labels, -100)
    labels[:, -1] = tokenizer.eos_token_id
    input_ids = input_ids[:, :-1].contiguous()
    labels = labels[:, 1:].contiguous()
    attention_mask = input_ids != tokenizer.pad_token_id
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

def collate_fn(batch, tokenizer=None):
    batch_collated = {}
    for key in batch[0]:
        values = [example[key] for example in batch]
        batch_collated[key] = torch.tensor(values, dtype=torch.long)
    return batch_collated

def save_model(model, tokenizer, path):
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    print(f"✅ Model saved to {path}")

def combine_input_output(input_ids, labels, logits, tokenizer):
    input_ids_rolled = torch.roll(input_ids, shifts=-1, dims=1)
    predictions = logits.argmax(axis=-1)
    combined_labels = torch.where(
        labels == tokenizer.pad_token_id, input_ids_rolled, predictions)
    output_str = tokenizer.batch_decode(combined_labels)
    return output_str

def main():
    args = parse_args()
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = "cpu"
    accelerator = Accelerator(gradient_accumulation_steps=args.grad_accum) 
    device = accelerator.device   
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    latest_model_dir = os.path.join(args.output_dir, "latest")
    best_model_dir = os.path.join(args.output_dir, "best")
    os.makedirs(latest_model_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    train_df, test_df = load_data(
        filepath=args.data_path,
        tokenizer=tokenizer,
        test_size=args.test_size,
        random_seed=args.seed,
    )
    train_dataset = Dataset.from_pandas(train_df)
    test_dataset = Dataset.from_pandas(test_df)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False)

    model = AutoModelForCausalLM.from_pretrained(args.model_id).to(device)
    print("Loaded the model")
    # LoRA configuration from argparse
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=args.r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "v_proj"]
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    optimizer = AdamW(model.parameters(),
                      lr=args.learning_rate, weight_decay=0.01)
    # model, optimizer = accelerator.prepare(model, optimizer)
    scheduler = get_scheduler(
        "linear", optimizer=optimizer, num_warmup_steps=0,
        num_training_steps=args.epochs * len(train_loader)
    )
    model, optimizer = accelerator.prepare(model, optimizer )
    
    # loss_fn = nn.CrossEntropyLoss(reduction="mean")
    best_accuracy = 0
    num_steps = 0
    total_loss = []
    loss_fn = nn.CrossEntropyLoss(reduction="mean")

    print(f"Train batches: {len(train_loader)} | Test batches: {len(test_loader)}")
    print("\n🔍 Running initial evaluation...")
    base_metrics = test_model(test_loader, model, tokenizer, device)
    print("📊 Initial metrics:\n", "\n".join([f"{k}: {v:.3f}" for k, v in base_metrics.items()]))

    for epoch in range(args.epochs):
        print(f"\n\n🧪 Epoch {epoch + 1}/{args.epochs}")
        model.train()

        for batch in train_loader:
            inputs = tokenize_function(batch, tokenizer, device)
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"]
            )
            logits = outputs.logits
            loss = loss_fn(logits.view(-1, logits.size(-1)),
                           inputs["labels"].view(-1))
            loss = loss / args.grad_accum
            accelerator.backward(loss)
            if (num_steps + 1) % args.grad_accum == 0:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            scheduler.step()
            num_steps += 1
            total_loss.append(loss.detach().cpu().item())

            if num_steps % args.logging_steps == 0:
                output_str = combine_input_output(
                    inputs["input_ids"], inputs["labels"], logits, tokenizer)
                print(
                    f"🔁 Step {num_steps} | Avg Train Loss: {np.mean(total_loss):.4f}")
                total_loss = []
        save_model(model, tokenizer, latest_model_dir)

        model.eval()
        eval_metrics = test_model(test_loader, model, tokenizer, device)
        print(f"\n✅ Evaluation after epoch {epoch + 1}:\n" +
              "\n".join([
                  f"\033[32m{k}: {v:.3f}\033[0m \033[31m(Base {k}: {base_metrics[k]:.3f})\033[0m"
                  for k, v in eval_metrics.items()
              ]))

        if eval_metrics["accuracy"] > best_accuracy:
            save_model(model, tokenizer, best_model_dir)
            best_accuracy = eval_metrics["accuracy"]
            print("Saved best Model")

if __name__ == "__main__":
    print("Running")
    print(config)
    set_seed(config['seed'])
    # total_memory = torch.cuda.get_device_properties(0).total_memory
    # # Reserve gpu RAM--we need all for this
    # dummy_tensor = torch.empty(int(total_memory * 0.8), dtype=torch.uint8, device='cuda')
    # del dummy_tensor
    gc.collect()
    torch.cuda.empty_cache()
    main()
# python finetune.py --data_path "data/verifier_sample1.json" --test_size 0.5 --output_dir "models/tester"
# python finetune.py --data_path "data/verifier_sample1.json" --test_size 0.5 --output_dir "models/tester" --device "mps"
# CUDA_VISIBLE_DEVICES=3 python finetune.py --data_path "verifier_data/ui_verifier_base.json" --test_size 0.05 --output_dir "models/ui-llama32"
# CUDA_VISIBLE_DEVICES=1 python finetune.py --data_path "verifier_data/mimic_verifier_base.json" --test_size 0.05 --output_dir "models/mimic-llama32"
