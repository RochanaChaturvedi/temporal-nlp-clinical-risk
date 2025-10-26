import json, pandas as pd
import numpy as np
import ast
from transformers import  AutoModelForCausalLM, AutoTokenizer#, pipeline as transformer_pipeline
from accelerate import Accelerator
from accelerate.utils import gather_object
from typing import List
import torch, gc, os, numpy as np, time, ast, string, random
import json, re, ipdb
import torch.nn.functional as F
from sklearn.metrics import classification_report, roc_auc_score
from configs import *

accelerator = Accelerator()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed: int):
    random.seed(seed)  # Set Python random seed
    np.random.seed(seed)  # Set NumPy random seed
    torch.manual_seed(seed)  # Set PyTorch random seed for CPU
    torch.cuda.manual_seed(seed)  # Set PyTorch random seed for the current GPU
    torch.cuda.manual_seed_all(seed)  # Set PyTorch random seed for all GPUs
    torch.backends.cudnn.deterministic = True  # Make CUDA deterministic (slower)
    torch.backends.cudnn.benchmark = False  # Disable benchmark for reproducibility

VALID_CLASSES = ["true", "false"]

# SYSTEM_PROMPT = {
#     "role": "system",
#     "content": """You are a helpful medical assistant. Based on the patient's information and the history of medical notes from one or more visits, assess if this patient has liklihood of being diagnosed with Type 2 diabetes in the near future.
# You must respond with either:
# - true
# - false

# No explanation is needed. Only output one of the two labels above."""
# }
SYSTEM_PROMPT = {"role": "system",
    "content":"""You are a helpful medical assistant. Based on the patient's information and the history of medical notes from one or more visits, assess the likelihood/risk of this patient being diagnosed with Type 2 diabetes in the near future.
Make assessment based on **CONCRETE** medical evidences and how patient's condition progressed. Do not solely rely on age as a risk factor.
# Prediction Format:
## Risk of Type 2 Diabetes:** [True/False]

## Explanation:[Provide a brief explanation of the reasoning for the prediction.]
"""}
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
    try:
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
    except Exception as E:
        print(f"error parsing list: {E}")

def prepare_prompts(inputs, tokenizer):
    messages = build_messages(inputs)
    prompts = tokenize_with_chat_template(tokenizer, messages)
    batches=[prompts[i:i + config['batch_size']] for i in range(0, len(prompts), config['batch_size'])]  
    batches_tok=[]
    for prompt_batch in batches:
        batches_tok.append(tokenizer(prompt_batch, padding=True, return_tensors="pt", 
                            add_special_tokens=False).to(device))
    return batches_tok    

def create_dir_if_not_exist(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)

def complete(model, tokenizer, inputs: List[str]):
    accelerator.wait_for_everyone()    
    start=time.time()
    true_token_id = tokenizer.encode("true", add_special_tokens=False)[0]
    false_token_id = tokenizer.encode("false", add_special_tokens=False)[0]
    true_sptoken_id = tokenizer.encode(" true", add_special_tokens=False)[0]
    false_sptoken_id = tokenizer.encode(" false", add_special_tokens=False)[0]
    with accelerator.split_between_processes(inputs) as ins:
        results=dict(outputs=[], yesnoprobs=[])
        prompt_batches = prepare_prompts(ins, tokenizer)
        for prompts_tokenized in prompt_batches:
            outputs = model.generate(**prompts_tokenized, 
                                    max_new_tokens=config['MAX_NEW_TOKENS'],
                                    pad_token_id=tokenizer.eos_token_id, 
                                    eos_token_id= [tokenizer.eos_token_id, 
                                                    tokenizer.convert_tokens_to_ids("<|eot_id|>")],
                                    do_sample=False,top_p=None,
                                    return_dict_in_generate=True,
                                    output_scores=True
                                )
            token_scores = outputs.scores
            input_length = prompts_tokenized["input_ids"].shape[1]            
            generated_tokens = outputs.sequences[:,input_length:]
            yes_no_probs={}
            decoded_tokens = []
            for i in range(generated_tokens.shape[0]):
                tok_prob = []
                dec_tok=[]
                out_scores = [step_scores[i] for step_scores in token_scores]
                for tok, out_score in zip(generated_tokens[i], out_scores):
                    if tok in  [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("")]: continue
                    outprobs = torch.nn.functional.softmax(out_score, dim=-1)
                    token_str = tokenizer.decode(tok)
                    dec_tok.append(token_str)
                    if token_str.strip().lower() in VALID_CLASSES:
                        generated_prob = outprobs[tok].item()
                        yes_prob = outprobs[true_token_id].item()+outprobs[true_sptoken_id].item()
                        no_prob = outprobs[false_token_id].item()+outprobs[false_sptoken_id].item()
                        if i not in yes_no_probs.keys(): yes_no_probs[i]=[]
                        yes_no_probs[i].append({"generated": token_str, "generated_prob": generated_prob, "true_prob": yes_prob, "false_prob": no_prob})         
                decoded_tokens.append(dec_tok)  
                if i not in yes_no_probs.keys(): yes_no_probs[i]=[]            
            results["outputs"].extend(decoded_tokens)
            results["yesnoprobs"].extend(yes_no_probs.values())
        results = [ results ] 
    results_gathered=gather_object(results)
    if accelerator.is_main_process:
        print(f"time elapsed: {round((time.time()-start)/3600,4)}")
    return (results_gathered[0]['outputs'], results_gathered[0]['yesnoprobs'])

def extract_first_dict(lst):
    if isinstance(lst, list) and len(lst) > 0 and isinstance(lst[0], dict):
        return lst[0]
    return {}

if __name__=="__main__":
    print(config)
    torch.cuda.empty_cache()
    gc.collect()
    set_seed(config['SEED'])
    print("Loading the model")
    tokenizer = AutoTokenizer.from_pretrained(modelpath, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(modelpath, device_map={"": accelerator.process_index})
    df = pd.read_csv(datapath)
    df['input'] = df.apply(noteeval, axis = 1)  
    if "mimic" in config['data']:
        df["labels"] = df.AIM_GROUP.apply(lambda x: "true" if x=="yes" else "false" if x=="no" else "na")
    else:
        df["labels"] = df["AIM_GROUP"].apply(lambda x: "true" if x==1 else "false" if x==0 else "na")
    df = df[df["labels"].str.lower().isin(VALID_CLASSES)].copy()
    print(f"label distribution: {df.labels.value_counts()}")
    outputs, probs  = complete(model, tokenizer, df['input'].values)#call verifier#combined_df[f'pred_{0}'] == combined_df['AIM_GROUP']
    df[f'pred'] = outputs
    df["pred"] = df['pred'].apply(lambda x:"".join(x))
    df[f'out'] = df[f'pred'].apply(lambda x: "false" if 'false' in x.lower() else "true")
    df['prob'] = probs
    df_probs = df['prob'].apply(extract_first_dict).apply(pd.Series)
    df = df.join(df_probs)
    df.to_csv(f"{outpath}", index= False)
        
    print(classification_report(df['labels'], df['out'], digits=4))
    df[['PATIENT_ID', 'AIM_GROUP', 'pred', 'prob', "generated","generated_prob","true_prob","false_prob"]].to_csv(deid_results_path, index= False)
    df.AIM_GROUP=df.AIM_GROUP.map({"yes":1, "no":0})
    print(roc_auc_score(df.AIM_GROUP, df.true_prob))