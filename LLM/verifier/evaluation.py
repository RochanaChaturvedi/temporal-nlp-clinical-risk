import pandas as pd
from dataset_utils import extract_label_from_output, VALID_CLASSES

device = "cuda"  # Change to your device (cuda, cpu, or mps)


def generate_outputs(prompts: list[str], model, tokenizer):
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


def test_model(dataloader, model, tokenizer):
    """Test the model and return accuracy and invalid predictions count."""
    comparison_data = {"predictions": [], "labels": []}

    # Iterate through the test batches
    for batch in dataloader:
        prompts = batch["prompt"]
        ground_truth = batch["labels"]

        # Generate predictions
        predictions = generate_outputs(
            prompts=prompts, model=model, tokenizer=tokenizer)

        # Store the results
        comparison_data["predictions"].extend(predictions)
        comparison_data["labels"].extend(ground_truth)

    # Create a DataFrame for easy comparison
    comparison_df = pd.DataFrame(comparison_data)

    # Calculate accuracy
    accuracy = (comparison_df["labels"] == comparison_df["predictions"]).mean()

    # Calculate invalid predictions (those not in VALID_CLASSES)
    num_invalid_pred = (
        ~comparison_df["predictions"].isin(VALID_CLASSES)).mean()

    # Return the evaluation metrics
    return {"accuracy": accuracy, "invalid predictions": num_invalid_pred}
