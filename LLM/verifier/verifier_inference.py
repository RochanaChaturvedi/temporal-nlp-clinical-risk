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

accelerator = Accelerator()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config={'data':"ui", "split":"matched_test",#"train_undersampled", 
'runs':10, 'BATCH_SIZE':1,'SEED':42,'MAX_NEW_TOKENS':20, 'modelname':'ui-llama32_30epoch_highlr'}

filepath = f"../inference/output/{config['data']}/{config['split']}/i.jsonl"
outpath = f"output/{config['data']}/{config['split']}/"
deid_results_path = f"output/{config['data']}/{config['split']}/deid/"
modelpath = f"./models/{config['modelname']}/best"

def set_seed(seed: int):
    random.seed(seed)  # Set Python random seed
    np.random.seed(seed)  # Set NumPy random seed
    torch.manual_seed(seed)  # Set PyTorch random seed for CPU
    torch.cuda.manual_seed(seed)  # Set PyTorch random seed for the current GPU
    torch.cuda.manual_seed_all(seed)  # Set PyTorch random seed for all GPUs
    torch.backends.cudnn.deterministic = True  # Make CUDA deterministic (slower)
    torch.backends.cudnn.benchmark = False  # Disable benchmark for reproducibility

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

def prepare_prompts( inputs, outputs, tokenizer):
    messages = build_messages(inputs, outputs)
    prompts = tokenize_with_chat_template(tokenizer, messages)
    batches=[prompts[i:i + config['BATCH_SIZE']] for i in range(0, len(prompts), config['BATCH_SIZE'])]  
    batches_tok=[]
    for prompt_batch in batches:
        batches_tok.append(tokenizer(prompt_batch, padding=True, return_tensors="pt", 
                            add_special_tokens=False).to(device))
    return batches_tok

def create_dir_if_not_exist(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)

def complete(model, tokenizer, inputs: List[str], outputs: List[str]):
    accelerator.wait_for_everyone()    
    start=time.time()
    true_token_id = tokenizer.encode("correct", add_special_tokens=False)[0]
    false_token_id = tokenizer.encode("incorrect", add_special_tokens=False)[0]
    true_sptoken_id = tokenizer.encode(" correct", add_special_tokens=False)[0]
    false_sptoken_id = tokenizer.encode(" incorrect", add_special_tokens=False)[0]
    with accelerator.split_between_processes([inputs, outputs]) as [ins, outs]:
        results=dict(outputs=[], yesnoprobs=[])
        prompt_batches = prepare_prompts(ins, outs, tokenizer)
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
                    if token_str.strip().lower() in ["correct", "incorrect"]:
                        generated_prob = outprobs[tok].item()
                        yes_prob = outprobs[true_token_id].item()+outprobs[true_sptoken_id].item()
                        no_prob = outprobs[false_token_id].item()+outprobs[false_sptoken_id].item()
                        if i not in yes_no_probs.keys(): yes_no_probs[i]=[]
                        yes_no_probs[i].append({"verify_generated": token_str, "verify_generated_prob": generated_prob, "correct_prob": yes_prob, "incorrect_prob": no_prob})         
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

def combine(row):
    pred = row['pred']
    pred = "True" if pred==1 else "False" #ignoring pred==2 case
    explanation = row['explanation']
    row['output'] = f"## Risk of Type 2 Diabetes:** {pred}" +"\n"+f"## Explanation: {explanation}"
    return row

if __name__=="__main__":
    torch.cuda.empty_cache()
    gc.collect()
    set_seed(config['SEED'])
    print("Loading the model")
    tokenizer = AutoTokenizer.from_pretrained(modelpath, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(modelpath, device_map={"": accelerator.process_index})
    if config['split']=="train_undersampled":
        data = pd.read_json(filepath.replace("i.jsonl", "train.jsonl"), lines=True)
        data =data[['PATIENT_ID', "input"]]
    for i in range(config['runs']):
        # print(f'filepaht: {filepath.replace("i.jsonl", f"{i}.jsonl")}')
        df = pd.read_json(filepath.replace("i.jsonl", f"{i}.jsonl"), lines=True)
        if config['split']=="train_undersampled":
            df = df.merge(data, on="PATIENT_ID")
            df = df.apply(combine, axis=1)
        outputs, probs  = complete(model, tokenizer, df['input'].values, df['output'].values)#call verifier#combined_df[f'pred_{0}'] == combined_df['AIM_GROUP']
        df[f'verify_pred'] = outputs
        df["verify_pred"] = df['verify_pred'].apply(lambda x:"".join(x))
        df[f'verify_out'] = df[f'verify_pred'].apply(lambda x: "incorrect" if 'incorrect' in x.lower() else "correct")
        df['prob'] = probs
        df_probs = df['prob'].apply(extract_first_dict).apply(pd.Series)
        df = df.join(df_probs)
        df.to_csv(f"{outpath}/verifier_out_{i}.csv", index= False)
        
        if "mimic" in config['data']:
            df.AIM_GROUP = df.AIM_GROUP.apply(lambda x: 1 if x=="yes" else 0)
            df[["PATIENT_ID","AIM_GROUP","GENDER","RACE","AGE_AT_END","AGE_GROUP","pred","verify_out","generated","generated_prob","True_prob","False_prob","verify_generated","verify_generated_prob","correct_prob","incorrect_prob"]].to_json(f"{deid_results_path}/{i}.jsonl", orient='records', lines=True)
        else:
            df[["PATIENT_ID","AIM_GROUP","GENDER","RACE","ETHNICITY","AGE_AT_END","AGE_GROUP","EARLIEST_DX_DATE","pred","verify_out", "generated","generated_prob","True_prob","False_prob","verify_generated","verify_generated_prob","correct_prob","incorrect_prob"]].to_json(f"{deid_results_path}/{i}.jsonl", orient='records', lines=True)        
