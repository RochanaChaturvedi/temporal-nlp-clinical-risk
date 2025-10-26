import pandas as pd
import json, re
from sklearn.model_selection import train_test_split
from configs import config
import ast

VALID_CLASSES = ["true", "false"]

SYSTEM_PROMPT = {
    "role": "system",
    "content": """You are a helpful medical assistant. Based on the patient's information and the history of medical notes from one or more visits, assess if this patient has liklihood of being diagnosed with Type 2 diabetes in the near future.
You must respond with either:
- true
- false

No explanation is needed. Only output one of the two labels above."""
}

POST_MESSAGE = {
    "role": "assistant",
    "content": "Answer:"
}

def build_messages(questions):
     return [
        [
            SYSTEM_PROMPT,
            {"role": "user", "content": q},
            POST_MESSAGE,
        ]
        for q in questions
    ]

def tokenize_with_chat_template(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, continue_final_message=True
    )


def prepare_demhead_mimic(row):
    race= " black" if row["RACE"]=="BLACK/AFRICAN AMERICAN " else " white" if row["RACE"]=="WHITE" else " hispanic" if row["RACE"] =="HISPANIC" else " asian"
    gender = " male" if row["GENDER"]=="M" else " female"
    age = f'{row["AGE_AT_END"]} y.o.'
    header = f'Patient is {age}{race}{gender}.'
    return header

def noteswdates(notes, dates):
    l = []
    for (note, date) in zip(notes, dates):
        note = note.replace("\n", " ")
        note = re.sub(r' {2,}' , ' ', note)
        note = note.strip()
        text = "Note Date : " + date + "\nnote\n " + note
        l.append(text)
    return l

def noteeval(row):
    # try:
        l = ast.literal_eval(row["input"])
        l = l[-config['NNOTES']:]
        if "mimic" in config['data']:
            dates = ast.literal_eval(row['NOTE_DATE'])
            dates = dates[-config['NNOTES']:]
            l = noteswdates(l, dates)
        l = "\n\n".join(l)
        if config['use_dem']:
            if "mimic" in config['data']:
                dem_text = prepare_demhead_mimic(row)
            else:
                dem_text = row['dem_text']
            l = dem_text+"\n"+l
        l = "Case History:\n\n" +l
        return l
    # except Exception as E:
    #     print(f"error parsing list: {E}")

def preprocess(df, tokenizer):
    df['input'] = df.apply(noteeval, axis = 1)  
    messages = build_messages(df["input"].values)
    df["prompt"] = tokenize_with_chat_template(tokenizer, messages)
    if "mimic" in config['data']:
        df["labels"] = df.AIM_GROUP.apply(lambda x: "true" if x=="yes" else "false" if x=="no" else "na")
    else:
        df["labels"] = df["AIM_GROUP"].apply(lambda x: "true" if x==1 else "false" if x==0 else "na")
    df = df[df["labels"].str.lower().isin(VALID_CLASSES)].copy()
    print(f"label distribution: {df.labels.value_counts()}")
    return df

def load_data(filepath, tokenizer, test_size=0.05, random_seed=42):
    df = pd.read_csv(filepath)
    df_train, df_test = train_test_split(df, test_size=test_size, random_state=random_seed, 
                                            stratify = df['AIM_GROUP'], shuffle=True)
    df_train = preprocess(df_train, tokenizer)
    df_test = preprocess(df_test, tokenizer)
    df_train = df_train[['PATIENT_ID', 'labels', "prompt"]]
    df_test = df_test[['PATIENT_ID', 'labels', "prompt"]]
    return df_train, df_test


