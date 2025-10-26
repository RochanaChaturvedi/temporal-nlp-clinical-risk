config = {"includeKG":False,
          'modelpath' : '../../pretrained/llama3.1-8b',
          'batch_size' : 1,
          'NNOTES' : 2,
          'data':'ui',
          'split' : "matched_test",#"train_undersampled",#"matched_test", #"intersection_diabete_mimic_ps_matched_train",#"uihealth/matched_test", 
          'TEMPERATURE' : 0.0, #1.0,#0.5,0.001
          'MAX_NEW_TOKENS': 1000,
          'use_dem' : True,
          'seed' : 42,
          'runs':1
        }
output_path = f"output/{config['data']}/"
timeline_path = f"verbalized_data/{config['data']}/"
deid_results_path = f"output/{config['data']}/{config['split']}/deid/"
# if config['simple']:
sysPrompt = """You are a helpful medical assistant. Based on the patient's information and the history of medical notes from one or more visits, assess the likelihood/risk of this patient being diagnosed with Type 2 diabetes in the near future.
Make assessment based on **CONCRETE** medical evidences and how patient's condition progressed. Do not solely rely on age as a risk factor.
# Prediction Format:
## Risk of Type 2 Diabetes:** [True/False]

## Explanation:[Provide a brief explanation of the reasoning for the prediction.]
"""

bestGuessPrompt = """You are a helpful medical assistant. Based on the patient's information and the history of medical notes from one or more visits, assess the likelihood/risk of this patient being diagnosed with Type 2 diabetes in the near future.
Make assessment based on **CONCRETE** medical evidences and how patient's condition progressed. Do not solely rely on age as a risk factor.
Your output will not be used for medical decision-making, take your best guess based on the information provided.
# Prediction Format:
## Risk of Type 2 Diabetes:** [True/False]

## Explanation:[Provide a brief explanation of the reasoning for the prediction.]
"""
