import pandas as pd
from dataset_utils import VALID_CLASSES
import torch


def generate_outputs(prompts: list[str], model, tokenizer, device):
    """Generate model predictions for a list of prompts."""
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

    # Tokenize inputs
    tokenized = tokenizer(
        prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(device)

    # Generate outputs (predictions)
    output_batch = model.generate(input_ids=tokenized["input_ids"], attention_mask=tokenized["attention_mask"],
                                  max_new_tokens=20, do_sample=False, top_p=None)

    # Decode and process outputs
    decoded_batch = tokenizer.batch_decode(
        output_batch, skip_special_tokens=True)

    # print(decoded_batch)

    predictions = extract_label_from_output(decoded_batch, tokenizer)

    return predictions


def extract_label_from_output(generated_outputs, tokenizer):
    return [
        x.lower().split("answer:")[-1].split(tokenizer.eos_token)[0].strip()
        for x in generated_outputs
    ]

def test_model(dataloader, model, tokenizer, device):
    """Test the model and return accuracy and invalid predictions count."""
    comparison_data = {"predictions": [], "labels": []}
    model.eval()
    # Iterate through the test batches
    # with torch.no_grad:
    for batch in dataloader:
        prompts = batch["prompt"]
        ground_truth = batch["labels"]
        predictions = generate_outputs(
            prompts=prompts, model=model, tokenizer=tokenizer, device=device)
        comparison_data["predictions"].extend(predictions)
        comparison_data["labels"].extend(ground_truth)
    # Create a DataFrame for easy comparison
    comparison_df = pd.DataFrame(comparison_data)

    # Accuracy
    accuracy = (comparison_df["labels"] == comparison_df["predictions"]).mean()
    num_invalid_pred = (
        ~comparison_df["predictions"].isin(VALID_CLASSES)).mean()


    return {
        "accuracy": accuracy,
        "invalid predictions": num_invalid_pred
    }
