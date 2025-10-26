from os.path import dirname, join, realpath

# CUI_EMB_DIM = 500
BERT_EMB_DIM =1000 # span_embedding dim in spantrex is 1000 .
CUI2VEC_PATH = "../../pretrained/cui2vec_pretrained.csv"
CUI2VEC_DIM = 500

config = {'hidden_channels': 1024, 'num_layers': 2, 'use_dem': False, 
            'trexmodel':'spantrex'#'graphtrex',#spantrex
            'dropout': 0.25,#0.3,
            'TRAIN': True,
            'patience': 7,
            'kfolds' :3,
            'num_epochs': 20, #25
            'batch_size': 8, #16 
            'initial_lr': 1e-3,#5e-4,
            'weight_decay': 1e-5, 
            'warmup_rate': 0.1, #try 0.5
            'SEED':42,
            'cnn_kernel_size':3,
            'visits': 5, 
            'scheduler':'lambda',#'lambda', 'exponential'
            'optimizer':'adam',#'adam', sgd
            'gamma':0.95,
            'momentum':0.9,
            'embedding_mode':"both",#cui/both/bert
            'gnn_fn':'graphsage',#graphsage','GAT',RGCN
            'classifier':'gnn',#'gnn-llm','gnn','clstm',
            'aggregation_fn':'rnn',#"rnn",#"transformer",
            'dataset':'ui',#'ui','#'mimic'
            'add_res':True,#True,#False for mimic, True for ui
            'pool_node_type':False,#very poor
            'filter_edges':False, #'temporal',#'temporal',False,'remap','kg'
            'keep_nodes':False,#[list of node indices]
            'version': '2',#'1', 
            'include_types_insage':False,   
        }
        
ALL_NODE_TYPES = ['DATE', 'TREATMENT', 'PROBLEM',  'TEST', 'DCT','CLINICAL_DEPT',         
                'EVIDENTIAL', 'TIME', 'DURATION', 'FREQUENCY', 'OCCURRENCE',
                'aapp', 'acab', 'acty', 'aggp', 'amas', 'amph', 'anab', 'anim', 'anst', 'antb', 'arch', 'bacs', 'bact', 'bdsu', 'bdsy', 'bhvr', 'biof', 'bird', 'blor', 'bmod', 'bodm', 'bpoc', 'bsoj', 'celc', 'celf', 'cell', 'cgab', 'chem', 'chvf', 'chvs', 'clas', 'clna', 'clnd', 'cnce', 'comd', 'crbs', 'diap', 'dora', 'drdd', 'dsyn', 'edac', 'eehu', 'elii', 'emod', 'emst', 'enty', 'enzy', 'euka', 'evnt', 'famg', 'ffas', 'fish', 'fndg', 'fngs', 'food', 'ftcn', 'genf', 'geoa', 'gngm', 'gora', 'grpa', 'grup', 'hcpp', 'hcro', 'hlca', 'hops', 'horm', 'humn', 'idcn', 'imft', 'inbe', 'inch', 'inpo', 'inpr', 'irda', 'lang', 'lbpr', 'lbtr', 'mamm', 'mbrt', 'mcha', 'medd', 'menp', 'mnob', 'mobd', 'moft', 'mosq', 'neop', 'nnon', 'npop', 'nusq', 'ocac', 'ocdi', 'orch', 'orga', 'orgf', 'orgm', 'orgt', 'ortf', 'patf', 'phob', 'phpr', 'phsf', 'phsu', 'plnt', 'podg', 'popg', 'prog', 'pros', 'qlco', 'qnco', 'rcpt', 'rept', 'resa', 'resd', 'rnlw', 'sbst', 'shro', 'socb', 'sosy', 'spco', 'tisu', 'tmco', 'topp', 'virs', 'vita', 'vtbt'
            ]

ALL_EDGE_TYPES = ["BEFORE", "SIMULTANEOUS", 'T186', 'T177', 'T163', 'T198', 'T176', 'T154', 'T162', 'T153', 'T141', 'T179', 'T178', 'T146', 'T186', 'T151', 'T145', 'T166', 'T193', 'T172', 'T182', 'T158', 'T159', 'T175', 'T150', 'T180', 'T138', 'T134', 'T164', 'T161', 'T143', 'T147', 'T135', 'T165', 'T174', 'T142', 'T183', 'T155', 'T133', 'T173', 'T140', 'T188', 'T149', 'T157', 'T152', 'T144', 'T199', 'T202', 'T137', 'T156', 'T148', 'T160']
if config['version']=='1': ALL_EDGE_TYPES.append("SYNONYM")