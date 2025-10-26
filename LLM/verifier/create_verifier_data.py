import json, pandas as pd
import numpy as np
import ast

filepath = f"../inference/output/ui/train_undersampled/i.jsonl"
id_cols = ['AIM_GROUP', 'PATIENT_ID', 'GENDER', 'RACE', 'AGE_AT_END', 'AGE_GROUP']


prob_cols = [f'generated_prob_{i}' for i in range(5)]
pred_cols = [f'pred_{i}' for i in range(5)]
config = { 'NNOTES' : 2,'use_dem' : True}

def combine(row):
    pred = row['pred']
    pred = "True" if pred==1 else "False"
    explanation = row['explanation']
    row['output'] = f"## Risk of Type 2 Diabetes:** {pred}" +"\n"+f"## Explanation: {explanation}"
    row['correct'] = "True" if row['AIM_GROUP']==1 else "False"
    row['predicted'] = pred
    row['verify'] = "correct" if row['predicted']== row['AIM_GROUP'] else "incorrect"
    return row
    
if __name__=="__main__":
    combined_df = pd.read_json(filepath.replace("_i", "_0"), lines=True)
    combined_df.columns = [f'{col}_0'  if col in ['generated', 'generated_prob', 'True_prob', 
                                            'False_prob', 'pred', 'explanation'] 
                                else col for col in combined_df.columns]
    combined_df[f'correct_{0}'] = combined_df[f'pred_{0}'] == combined_df['AIM_GROUP']
    for i in range(1,5):
        df = pd.read_json(filepath.replace("_i", "_"+str(i)), lines=True)
        df.columns = [f'{col}_{i}'  if col in ['generated', 'generated_prob', 'True_prob', 
                                                'False_prob', 'pred', 'explanation'] 
                                    else col for col in df.columns]
        df[f'correct_{i}'] = df[f'pred_{i}'] == df['AIM_GROUP']
        combined_df = combined_df.merge(df, on = id_cols, how = "inner")
    combined_df['correct_count'] = combined_df[[f'correct_{i}' for i in range(5)]].sum(axis=1)
    combined_df=combined_df.reset_index(drop=True)
    mask_no_twos = ~combined_df[pred_cols].apply(lambda row: (row == 2).any(), axis=1)
    combined_df = combined_df[mask_no_twos].copy()#4853 instead of original 5525
    # combined_df['correct_count'].describe()
    # count    4853.000000
    # mean        2.567896
    # std         1.905046
    # min         0.000000
    # 25%         1.000000
    # 50%         3.000000
    # 75%         4.000000
    # max         5.000000
    #  combined_df[combined_df.correct_count==0].pred_0.value_counts()
    # 0    1033
    # 1      48
    # combined_df[combined_df.correct_count==5].pred_0.value_counts()
    # 0    1049
    # 1     115

    # sum((combined_df.correct_count<4)&(combined_df.correct_count>0))
    # 1836
    # sum((combined_df.correct_count<4)&(combined_df.correct_count>1))
    # 1134
    # combined_df['avg_generated_prob'] = combined_df[prob_cols].mean(axis=1)
    # combined_df[(combined_df.correct_count<4)&(combined_df.correct_count>0)].avg_generated_prob.describe()
    # sum((combined_df.correct_count<4)&(combined_df.correct_count>0)&(combined_df.avg_generated_prob<=.60))
    # sum((combined_df.correct_count<4)&(combined_df.correct_count>0)&(combined_df.avg_generated_prob<=.60)&(combined_df.avg_generated_prob>=.4))
    # sum((combined_df.correct_count<4)&(combined_df.correct_count>0)&(combined_df.avg_generated_prob<=.60))
    combined_df = combined_df[(combined_df.correct_count<4)&(combined_df.correct_count>0)]#&(combined_df.avg_generated_prob<=.60)]
    #1836
    #convert back to long form 
    dfs = []
    for i in range(5):
        df = combined_df[id_cols].copy()
        df['run_id'] = i
        df['generated'] = combined_df[f'generated_{i}']
        df['generated_prob'] = combined_df[f'generated_prob_{i}']
        df['True_prob'] = combined_df[f'True_prob_{i}']
        df['False_prob'] = combined_df[f'False_prob_{i}']
        df['pred'] = combined_df[f'pred_{i}']
        df['explanation'] = combined_df[f'explanation_{i}']
        df['correct'] = combined_df[f'correct_{i}']
        dfs.append(df)
    df['verify'] = df.correct.apply(lambda x: "correct" if x else "incorrect")
    df['correct'] = df.AIM_GROUP.apply(lambda x: "True" if x==1 else "False")
    # Concatenate into one long dataframe
    verifier_data_long = pd.concat(dfs, ignore_index=True)
    verifier_data_long.to_csv("output/mimic_verifier.csv", index= False)
   
    verifier_data_long = verifier_data_long[["input", "output","predicted", "correct", "verify"]]
    verifier_data_long = verifier_data_long.to_dict(orient='records')
    with open("output/mimic_verifier.json",'w') as f:
        json.dump(verifier_data_long, f, indent=2)

