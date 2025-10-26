import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from transformers import  AutoModelForCausalLM, AutoTokenizer#, pipeline as transformer_pipeline
from accelerate import Accelerator
from accelerate.utils import gather_object
from typing import List
import torch, gc, os, numpy as np, time, ast, string, random
from evaluation_metrics import *
from config import *
import json, re, ipdb
import torch.nn.functional as F

accelerator = Accelerator(mixed_precision="fp16")  # or "bf16" or None
# model_name = 
tokenizer = AutoTokenizer.from_pretrained(model_name)
llm_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

# accelerator = Accelerator()
MAX_NEW_TOKENS=1000
pd.set_option('display.max_rows', None)     # Show all rows
pd.set_option('display.max_columns', None)  # Show all columns
pd.set_option('display.width', None)        # Don't wrap to next line
pd.set_option('display.max_colwidth', None)

def set_seed(seed: int):
    random.seed(seed)  # Set Python random seed
    np.random.seed(seed)  # Set NumPy random seed
    torch.manual_seed(seed)  # Set PyTorch random seed for CPU
    torch.cuda.manual_seed(seed)  # Set PyTorch random seed for the current GPU
    torch.cuda.manual_seed_all(seed)  # Set PyTorch random seed for all GPUs
    torch.backends.cudnn.deterministic = True  # Make CUDA deterministic (slower)
    torch.backends.cudnn.benchmark = False  # Disable benchmark for reproducibility

def create_dir_if_not_exist(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)

def parse_simple(row):
    output  = row['output']
    # try:
        # pred = output.split("##")[1].strip().lower()
        # explanation = output.split("##")[-1].strip().replace("Explanation", "")
        # explanation = explanation.strip().strip(":").strip()
        # row['explanation'] = explanation
        # if "true" in pred: label =1
        # elif "false" in pred: label =0
        # else: label =2
        # row['pred'] = label
    # except:
    if "true" in output.lower() and "false" in output.lower():
        row['pred'] = 2
    elif "true" in output.lower():
        row['pred'] = 1
    elif "false" in output.lower():
        row['pred'] = 0
    else:
        print(f"exception parsing: {output}")
        row['pred'] = 2
    row['explanation'] = output
    return row

def prepare_prompts(notes, systemPrompt, tokenizer, batch_size):
    prompts = []
    print(f"sample input: {notes[0]}")
    for note in notes:
        prompts.append(f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>{systemPrompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{note}<|eot_id|>\n<|start_header_id|>assistant<|end_header_id|>\n\n")
    print(f"number of prompts: {len(prompts)}")
    batches=[prompts[i:i + batch_size] for i in range(0, len(prompts), batch_size)]  
    batches_tok=[]
    tokenizer.padding_side="left"     
    for prompt_batch in batches:
        batches_tok.append(tokenizer(prompt_batch, return_tensors="pt", padding='longest',
                                     truncation=False, pad_to_multiple_of=8,
                                     add_special_tokens=False).to("cuda"))
    return batches_tok

# def get_yes_no_probs(outprobs, tokenizer):
#     yes_prob = 0.0
#     no_prob = 0.0
#     for idx in range(outprobs.size(-1)):
#         decoded = tokenizer.decode([idx]).strip().lower()
#         if decoded == "true":
#             yes_prob += outprobs[idx].item()
#         elif decoded == "false":
#             no_prob += outprobs[idx].item()
#     return yes_prob, no_prob

def complete(model, tokenizer, prompts_all: List[str], systemPrompt):
    accelerator.wait_for_everyone()    
    start=time.time()
    true_token_id = tokenizer.encode("True", add_special_tokens=False)[0]
    false_token_id = tokenizer.encode("False", add_special_tokens=False)[0]
    true_sptoken_id = tokenizer.encode(" True", add_special_tokens=False)[0]
    false_sptoken_id = tokenizer.encode(" False", add_special_tokens=False)[0]
    # divide the prompt list onto the available GPUs 
    with accelerator.split_between_processes(prompts_all) as prompts:
        results=dict(outputs=[], yesnoprobs=[])
        # have each GPU do inference in batches
        prompt_batches = prepare_prompts(prompts, systemPrompt, tokenizer, config['batch_size'])
        for prompts_tokenized in prompt_batches:
            outputs = model.generate(**prompts_tokenized, 
                                        max_new_tokens=MAX_NEW_TOKENS,
                                        pad_token_id=tokenizer.eos_token_id, 
                                        eos_token_id= [tokenizer.eos_token_id, 
                                                        tokenizer.convert_tokens_to_ids("<|eot_id|>")],
                                        do_sample=True,
                                        temperature = config['TEMPERATURE'], 
                                        # top_p=config['TOP_P'],
                                        return_dict_in_generate=True,
                                        output_scores=True)
            token_scores = outputs.scores
            input_length = prompts_tokenized["input_ids"].shape[1]            
            generated_tokens = outputs.sequences[:,input_length:]
            # input_length:232
            # generated_tokens:10,4
            yes_no_probs={}
            decoded_tokens = []
            # print(f"generated_tokens.shape[0]::{generated_tokens.shape[0]}")
            for i in range(generated_tokens.shape[0]):
                tok_prob = []
                dec_tok=[]
                out_scores = [step_scores[i] for step_scores in token_scores]
                for tok, out_score in zip(generated_tokens[i], out_scores):
                # for step_idx, (tok, score) in enumerate(zip(generated_tokens[i], transition_scores[i])):
                    if tok in  [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("")]: continue
                    outprobs = torch.nn.functional.softmax(out_score, dim=-1)
                    # Decode token and normalize
                    token_str = tokenizer.decode(tok)
                    dec_tok.append(token_str)
                    if token_str.strip().lower() in ["true", "false"]:
                        generated_prob = outprobs[tok].item()
                        yes_prob = outprobs[true_token_id].item()+outprobs[true_sptoken_id].item()
                        no_prob = outprobs[false_token_id].item()+outprobs[false_sptoken_id].item()
                        if i not in yes_no_probs.keys(): yes_no_probs[i]=[]
                        yes_no_probs[i].append({"generated": token_str, "generated_prob": generated_prob, "True_prob": yes_prob, "False_prob": no_prob})  
                decoded_tokens.append(dec_tok)  
                if i not in yes_no_probs.keys(): yes_no_probs[i]=[]
                          
            # print(f"decoded_tokens: {decoded_tokens} prob: {token_probabilities}")
            results["outputs"].extend(decoded_tokens)
            results["yesnoprobs"].extend(yes_no_probs.values())
            # results["probs"].extend(token_probabilities)
            # results["num_tokens"]+=num_tokens
        results = [ results ] #transform to list, otherwise gather_object() will not collect correctly
    results_gathered=gather_object(results)
    if accelerator.is_main_process:
        # num_tokens=sum([r["num_tokens"] for r in results_gathered ])
        print(f"time elapsed: {round((time.time()-start)/3600,4)}")
    return (results_gathered[0]['outputs'], results_gathered[0]['yesnoprobs'])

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
        # print(row)

def extract_first_dict(lst):
    if isinstance(lst, list) and len(lst) > 0 and isinstance(lst[0], dict):
        return lst[0]
    return {}

if __name__ == "__main__":
    torch.cuda.empty_cache()
    gc.collect()
    set_seed(config['seed'])
    print("Loading the model")
    model = AutoModelForCausalLM.from_pretrained(config['modelpath'], device_map={"": accelerator.process_index},
                                                 torch_dtype=torch.bfloat16,)
    tokenizer = AutoTokenizer.from_pretrained(config['modelpath'])
    tokenizer.pad_token = tokenizer.eos_token    
    print("Reading the data...")
    ex = pd.read_csv(f"../../data/{config['data']}/{config['split']}.csv")
    ex['input'] = ex.apply(noteeval, axis = 1)    
    print(f"data size: {len(ex)} |{config}")   
    for i in range(config['runs']):#5 reasoning paths
        print(f"Run: {i}")
        df = ex
        outputs, probs  = complete(model, tokenizer, ex['input'].values, sysPrompt)
        df['out_tokens'] = outputs
        df['prediction_prob'] = probs
        df["output"] = df['out_tokens'].apply(lambda x:"".join(x))
        # if config['simple']:
        df = df.apply(parse_simple, axis =1)
        # else:
        #     df[f'pred'] = df.string_output.apply(parse)
        # while sum(df['pred']==2)>0: #run with bestGuessPrompt
        #     print("Running with bestGuessPrompt on model refusals")
        #     outputs, probs  = complete(model, tokenizer, df[df['pred']==2]['input'].values, bestGuessPrompt)
        #     df[df['pred']==2]['out_tokens']= outputs
        #     df[df['pred']==2]['prediction_prob'] = probs
        #     df[df['pred']==2]["string_output"] = df[df['pred']==2]['out_tokens'].apply(lambda x:"".join(x))
        #     df[df['pred']==2] = df[df['pred']==2].apply(parse_simple, axis =1)
        df_probs = df['prediction_prob'].apply(extract_first_dict).apply(pd.Series)
        df = df.join(df_probs)
        if "mimic" in config['data']:
            df.AIM_GROUP = df.AIM_GROUP.apply(lambda x: 1 if x=="yes" else 0)
            df = df[["AIM_GROUP","PATIENT_ID", "GENDER", "RACE", "AGE_AT_END", "AGE_GROUP", "pred", "input", "output", "generated", "generated_prob", "True_prob", "False_prob"]]
            df[["PATIENT_ID", "AIM_GROUP","GENDER", "RACE", "AGE_AT_END", "AGE_GROUP", "pred", "input", "output", "generated", "generated_prob", "True_prob", "False_prob"]].to_json(f"{deid_results_path}/{i}.jsonl", orient='records', lines=True)
        else:
            df = df[["AIM_GROUP","PATIENT_ID", "GENDER", "RACE", "ETHNICITY", "AGE_AT_END", "AGE_GROUP", "EARLIEST_DX_DATE", "pred", "input", "output", "generated", "generated_prob", "True_prob", "False_prob"]]
            df[["PATIENT_ID", "AIM_GROUP","GENDER", "RACE", "ETHNICITY", "AGE_AT_END", "AGE_GROUP", "EARLIEST_DX_DATE", "pred", "input", "output", "generated", "generated_prob", "True_prob", "False_prob"]].to_json(f"{deid_results_path}/{i}.jsonl", orient='records', lines=True)
        df.to_json(f"{output_path}/{config['split']}/{i}.jsonl", orient='records', lines=True)
        print("**********************************************************************")
        try:
            cm = confusion_matrix(df['AIM_GROUP'], df[f'pred'])
            print("Confusion Matrix")
            print(cm)
            print(classification_report(df['AIM_GROUP'], df['pred'], digits=4))
            print(f"AUC: {auc_score(df['AIM_GROUP'], df['pred'])}")
            fairness_results = []
            if "mimic" in config['data']:
                attributes = ['GENDER', 'RACE', 'AGE_GROUP']
            else:
                attributes = ['GENDER', 'RACE', 'ETHNICITY', 'AGE_GROUP']
            for attribute in attributes:
                for group in df[attribute].unique():
                    pdp = PDP(df['pred'], df[attribute], group)
                    eod = EOD(df['pred'], df['AIM_GROUP'], df[attribute], group)
                    fairness_results.append({'Attribute': attribute, 'Group': group, 'PDP': pdp, 'EOD': eod})
            results_df = pd.DataFrame(fairness_results)
            print(results_df)
            results_df['AttrGroup'] = results_df['Attribute'] + '-' + results_df['Group']
            results_df = results_df.pivot_table(index=None, columns='AttrGroup', values=['PDP', 'EOD'])
            print(results_df)
        except:
            continue