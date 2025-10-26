import os
import argparse
import torch, gc
# or from transformers import AdamW depending on your version
from torch.optim import AdamW
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
from accelerate import Accelerator
from peft import LoraConfig, get_peft_model
from datasets import Dataset
from dataset_utils import load_data, extract_label_from_output
from evaluation import test_model  # assumes you have a separate evaluation file

def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune LLaMA-3 for solution verification")
    parser.add_argument("--data_path", type=str,
                        required=True, help="Path to the JSON dataset")
    parser.add_argument("--model_id", type=str,
                        default="../../pretrained/llama3.2-1b")#2-1b")
    parser.add_argument("--output_dir", type=str,
                        default="models/peft_verifier")
    parser.add_argument("--test_size", type=float, default=0.05)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning_rate", type=float, default=6e-6)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--logging_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)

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

def save_model(model, tokenizer, path):
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    print(f"✅ Model saved to {path}")

def combine_input_output(input_ids, labels, logits, tokenizer):
    input_ids_rolled = torch.roll(input_ids, shifts=-1, dims=1)
    predictions = logits.argmax(axis=-1)
    combined_labels = torch.where(
        labels == -100, input_ids_rolled, predictions)
    output_str = tokenizer.batch_decode(combined_labels)
    return output_str

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = "cpu"
    accelerator = Accelerator(gradient_accumulation_steps=args.grad_accum)
    torch.manual_seed(args.seed)
    latest_model_dir = os.path.join(args.output_dir, "latest")
    best_model_dir = os.path.join(args.output_dir, "best")
    os.makedirs(latest_model_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_id)
    model = model.to(device)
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
    optimizer = AdamW(model.parameters(),
                      lr=args.learning_rate, weight_decay=0.01)
    model, optimizer = accelerator.prepare(model, optimizer)
    scheduler = get_scheduler(
        "linear", optimizer=optimizer, num_warmup_steps=0,
        num_training_steps=args.epochs * len(train_loader)
    )
    loss_fn = nn.CrossEntropyLoss(reduction="mean")
    best_accuracy = 0
    total_loss = []
    num_steps = 0

    print("\n🔍 Running initial evaluation...")
    base_metrics = test_model(test_loader, model, tokenizer)
    print("📊 Initial metrics:\n", "\n".join(
        [f"{k}: {v:.3f}" for k, v in base_metrics.items()]))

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
        eval_metrics = test_model(test_loader, model, tokenizer)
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
