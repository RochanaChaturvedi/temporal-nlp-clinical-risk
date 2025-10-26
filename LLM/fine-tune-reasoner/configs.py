config = {'modelpath' : ../../pretrained/llama3.2-1b',#llama3.1-8b'
          'batch_size' : 1,
          'epochs':30,
          'learning_rate':6e-6,
          'test_size':0.05,
          'NNOTES' : 2,
          'data':'mimic',#'ui',
          'split' : 'intersection_diabete_mimic_ps_matched_test',#_undersampled','matched_test', #"intersection_diabete_mimic_ps_matched_train",#"train_undersampled",#"matched_test", #"intersection_diabete_mimic_ps_matched_test",#"uihealth/matched_test", 
          'use_dem' : True,
          'SEED' : 42,
          'MAX_NEW_TOKENS':20, 
        }
datapath = f"../../data/{config['data']}/{config['split']}.csv"
modelpath = f"models/{config['data']}/llama32/best"
outpath = f"output/{config['data']}/{config['split']}.csv"
deid_results_path = f"output/{config['data']}/deid/{config['split']}.csv"
