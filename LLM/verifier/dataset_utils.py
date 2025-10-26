import pandas as pd
import json
from sklearn.model_selection import train_test_split

VALID_CLASSES = ["correct", "incorrect"]

SYSTEM_PROMPT = {
    "role": "system",
    "content": """You are a medical reasoning assistant. Given a sequence of clinical notes from a patient and an analysis predicting the risk of an imminent Type 2 Diabetes (T2D) diagnosis, judge if the analysis is correct or incorrect.
You must respond with either:
- correct
- incorrect

No explanation is needed. Only output one of the two labels above."""
}

POST_MESSAGE = {
    "role": "assistant",
    "content": "Answer:"
}

def build_messages(questions, solutions):
    return [
        [
            SYSTEM_PROMPT,
            {"role": "user", "content": f"{q}\n\n\nAnalysis\n\n\n: {s}"},
            POST_MESSAGE,
        ]
        for q, s in zip(questions, solutions)
    ]

def tokenize_with_chat_template(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, continue_final_message=True
    )

def preprocess(df, tokenizer):
    messages = build_messages(df["input"].values, df["output"].values)
    df["prompt"] = tokenize_with_chat_template(tokenizer, messages)
    df["labels"] = df["verify"].str.lower().str.strip()
    return df

def load_data(filepath, tokenizer, test_size=0.05, random_seed=42):
    with open(filepath, "r") as f:
        raw = json.load(f)

    df = pd.DataFrame(raw)
    df = df[df["verify"].str.lower().isin(VALID_CLASSES)].copy()

    df_train, df_test = train_test_split(
        df, test_size=test_size, random_state=random_seed, stratify = df['verify'], shuffle=True)

    df_train = preprocess(df_train, tokenizer)
    df_test = preprocess(df_test, tokenizer)

    return df_train, df_test

def extract_label_from_output(generated_outputs, tokenizer):
    return [ x.split("Answer:")[-1].split(tokenizer.eos_token)[0].strip().lower()
        for x in generated_outputs
    ]
