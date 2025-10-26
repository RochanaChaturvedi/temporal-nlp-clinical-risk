from __future__ import print_function

import os, random, json
import pandas as pd, re
from constants import *
import torch, ipdb
from ast import literal_eval
import time
from models.model import JointModel
from datetime import datetime#, timedelta
# from dateutil.relativedelta import relativedelta
from recognizers_text import Culture
from recognizers_date_time import DateTimeRecognizer
import gc
from transformers import AutoTokenizer, AutoModel
from semtype2text import *
import networkx as nx
# from tqdm import tqdm
from utils import *
from models.encoder import *
from tempeval import relation_to_timegraph
from os.path import join
import pickle
from itertools import combinations
from pymetamap import MetaMap
from sqlitedict import SqliteDict


model_variant = 'graphtrex'
CACHE_DIR = "umls/"
UMLS_CONCEPTS_SQLITE = join(CACHE_DIR, 'umls_concepts.sqlite')
METAMAP_PATH = '../../metamap/public_mm/bin/metamap20'

UMLS_CONCEPTS_SQLITE = join(CACHE_DIR, 'umls_concepts.sqlite')
UMLS_EMBS = join(CACHE_DIR, 'temporal_umls_emb.pkl')#'resources/umls_embeddings.pkl')
UMLS_SEMTYPES_FILE = join(CACHE_DIR, 'umls_semtypes.txt')
UMLS_RELTYPES_FILE = join(CACHE_DIR, 'umls_reltypes.txt')
UMLS_TEXT2GRAPH_FILE = join(CACHE_DIR, 'text2graph.json')
UMLS_EMBS_SIZE = 50 # https://github.com/r-mal/umls-embeddings

recognizer = DateTimeRecognizer(Culture.English)
extractor = recognizer.get_datetime_model()
# EDGE_TYPES_UMLS = []
MM_TYPES = ['aapp', 'acab', 'acty', 'anab', 
            'anst', 'antb',  'bacs', 'bact', 'bdsu', 'bdsy', 'bhvr',
            'biof', 'bird', 'blor', 'bodm', 'bpoc', 'bsoj', 'celc',
            'celf', 'cell', 'cgab', 'chem', 'chvf', 'chvs', 'clna',
            'clnd', 'cnce', 'comd', 'diap', 'dora', 'drdd', 'dsyn',
            'elii',  'emst', 'enzy', 'euka',
            'evnt', 'fish', 'fndg', 'fngs', 'food', 'ftcn',
            'genf', 'gngm', 'grpa', 'grup',
            'hlca', 'hops', 'horm', 'imft', 'inbe', 'inch',
            'inpo', 'irda', 'lbpr', 'lbtr', 
             'medd', 'menp', 'mobd', 'moft', 'neop',
            'nnon', 'ocac', 'orch', 'orga', 'orgf',
             'ortf', 'patf', 'phpr', 'phsf', 'phsu',
            'plnt', 'podg', 'qlco', 'qnco', 'rcpt',
              'sbst', 'socb', 'sosy',
            'tisu', 'tmco', 'topp', 'virs', 'vita', 
            'mamm', 'humn', 'rept', 'anim', 'orgm', 'vtbt', 
            'npop','ffas','emod','mbrt', 'mcha', 'hcpp', 'enty', 'phob', 'mnob', 'resd',
            'idcn', 'qlco', 'qnco', 'spco', 'mosq', 'nusq', 'amas', 'crbs', 'ocdi', 
            'orgt', 'hcro', 'pros', 'shro', 'popg', 'famg', 'aggp', 'clas'
            ]

os.environ["TOKENIZERS_PARALLELISM"] = "false"
string2emb= {}
# WINDOW_SIZE=512
# device = 'cuda'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed: int):
    """
    Set random seed for reproducibility.
    """
    random.seed(seed)  # Set Python random seed
    np.random.seed(seed)  # Set NumPy random seed
    torch.manual_seed(seed)  # Set PyTorch random seed for CPU
    torch.cuda.manual_seed(seed)  # Set PyTorch random seed for the current GPU
    torch.cuda.manual_seed_all(seed)  # Set PyTorch random seed for all GPUs
    torch.backends.cudnn.deterministic = True  # Make CUDA deterministic (slower)
    torch.backends.cudnn.benchmark = False  # Disable benchmark for reproducibility

def get_rel_triples():
  if os.path.exists(join(CACHE_DIR, "umls_rel_dict.pkl")):
    with open(CACHE_DIR+"umls_rel_dict.pkl", "rb") as file:
      rel_triples = pickle.load(file)
  else:
    rel_triples = {}
    with open(CACHE_DIR+"umls_rels.txt", "r") as file:
      triples = [(line.rstrip().split("|")) for line in file]
    for triple in triples:
        # print(triple)
        if (triple[0], triple[2]) in rel_triples:
          rel_triples[(triple[0], triple[2])].append(triple[1])#set the rel between a pair of entities
        else:
          rel_triples[(triple[0], triple[2])] = [triple[1]]
    # with  open(BASE_PATH+"umls_rel_dict.pkl",  "wb") as file:
    #   pickle.dump(rel_triples, file, protocol=pickle.HIGHEST_PROTOCOL)
  return rel_triples

def dict_to_networkx_with_sparse_features(graph_data):
    G = nx.MultiDiGraph()  # Or another graph type based on your needs    
    # Add nodes with attributes
    for node_id, node_type in graph_data["node_types"].items():
        # Extract features or provide defaults
        features = graph_data["node_features"].get(node_id, {})
        feature1 = features.get("cui", [])
        feature2 = features.get("pubmedbert_emb", [])  # Default to None if missing
        # Add node with attributes
        G.add_node(node_id, type=node_type, feature1=feature1, feature2=feature2)
    # Add edges with labels
    for src, dst, edge_type in graph_data["edges"]:
        if edge_type=="AFTER":
            G.add_edge(dst, src, label="BEFORE")
        else:
            G.add_edge(src, dst, label=edge_type)
        # if edge_type=="SIMULTANEOUS":
        #     G.add_edge(dst, src, label=edge_type)
    return G

def datainstance2file(inst, dct, transformer, autotokenizer):
    linkslist={}
    entlist, embeddings = {}, {}
    nodes = set()
    edges = set()
    id = inst['id']
    # del ents
    sqlitedict = SqliteDict(UMLS_CONCEPTS_SQLITE, autocommit=True)
    mention2entid, etype2cui2entid, cui2semtype, date2entid = {}, {'PROBLEM':{}, 'TREATMENT':{}, 'TEST':{}, 'CLINICAL_DEPT':{}}, {}, {}
    for ent in inst['entities']:
        etype = ent['label']
        # if etype=='CLINICAL_DEPT': continue #PHI
        eid = ent['entity_id']
        etext = ent['name']
        #   etext = entity.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('"', '&quot;').replace("'", '&#39;')
        sectime = ""
        if etype in ['ADMISSION', 'DISCHARGE']:
            sectime=etype
            etype= "DATE"
        cui = "" #unique dates/problem/treatment/test/department
        semtypes = set()
        if etype=="DATE":
            # cui = etext.lower()
            result = extractor.parse(etext, reference=dct)
            if len(result)>0:
                try:
                    res = result[0]
                    cui = res.resolution['values'][0]['timex'] 
                    if cui not in date2entid.keys():
                        date2entid[cui] = eid
                    mention2entid[eid] = date2entid[cui]
                except Exception as e:
                    print(f"            unable to normalize {etext}")
                    mention2entid[eid]=eid
            else:
                print(f"            no timex in {etext}")
                mention2entid[eid]=eid
        elif etype in ["PROBLEM", 'TREATMENT', 'TEST', 'CLINICAL_DEPT'] and re.search('[a-zA-Z0-9]', etext):
            raw_concepts=[]
            cui = etext.lower()
            if etext in sqlitedict:# Use cache
                raw_concepts = sqlitedict[etext]
                # if 'ConceptAA' in raw_concepts:
                raw_concepts = [concept for concept in raw_concepts if 'ConceptAA' not in str(type(concept))]
                sqlitedict[etext] = raw_concepts
            if len(raw_concepts)==0: # Use MetaMAP API
                METAMAP = MetaMap.get_instance(METAMAP_PATH)
                raw_concepts, error = METAMAP.extract_concepts([etext], [0])
                raw_concepts = [concept for concept in raw_concepts if 'ConceptAA' not in str(type(concept))]
                # print(f"metamap dic:{raw_concepts}")
                if len(raw_concepts)>0:
                    sqlitedict[etext] = raw_concepts
            if len(raw_concepts)>0: 
                raw_concepts = [concept for concept in raw_concepts if 'ConceptAA' not in str(type(concept))]
                try:
                    best_concept = sorted(raw_concepts, key=lambda c: float(c.score),  reverse=True)[0]  
                except Exception as e:
                    print(f"            error in {etext}: {raw_concepts}") 
                    raise e             
                semtypes = set(best_concept.semtypes[1:-1].split(','))
                cui = best_concept.cui
                if not len(semtypes.intersection(MM_TYPES)) == 0:
                    semtypes = list(semtypes); semtypes.sort() 
            if cui not in etype2cui2entid[etype].keys():
                etype2cui2entid[etype][cui] = eid
                cui2semtype[cui] = semtypes
            mention2entid[eid] = etype2cui2entid[etype][cui]
        else: #etype in occurrence, time, frequency, duration, evidential
            mention2entid[eid] = eid
        entlist[eid] = {"text":etext, "type":etype, "sectime":sectime, 'start': ent['start'], 'end': ent['end'], "cui":cui} 
        embeddings[eid] = ent['embedding']
    rel_triples = get_rel_triples()
    semtypes = set()
    nodes = set(eid for eid in mention2entid.values())
    for etype, cui2docid in etype2cui2entid.items():
        for cui, eid in cui2docid.items():
            semtypes.update(cui2semtype[cui])
            edges.update([(eid, 'T186', semtype) for semtype in cui2semtype[cui]]) # 'T186' = 'isa' relation
    nodes = list(nodes.union(semtypes))
    for pair in list(combinations(semtypes, 2)):
        if pair in rel_triples:
            edges.update([(pair[0], rel, pair[1]) for rel in rel_triples[pair]]) 
    sqlitedict.close()
    for rel in inst['interactions']:
        p1, p2 = rel['participants']
        # try:
        p1 = mention2entid[p1]
        p2 = mention2entid[p2]
        entity1 = entlist[p1]
        entity2 = entlist[p2]
        rtype = rel['label'].replace('OVERLAP','SIMULTANEOUS')
        rprob = rel["probability"]
        linkslist[str(p1)+"\t"+ entity1["text"]+"\t"+ str(p2)+"\t"+ entity2["text"]+"\t"+ rtype]= rprob   
        # except:
        #     continue #clinical dept is excluded so are the relations with it
    #sort linklist based on rprob
    linkslist = dict(sorted(linkslist.items(), key=lambda item: item[1], reverse=True))
    newtext = ""
    for key in linkslist.keys():
        line = key.split("\t")
        foo = id+'\t'+str(line[0])+'\t'+str(line[2])+'\t'+line[4]+'\n'
        newtext += foo + '\n' 
    tg = relation_to_timegraph.Timegraph() 
    tg = relation_to_timegraph.create_timegraph_from_weight_sorted_relations(newtext, tg) 
    #write to outfile 
    reduced_rels = tg.final_relations.strip().split("\n")
    # print(f"reduced_rels:{reduced_rels}")
    reduced_rel=[]
    for rel in reduced_rels:
        a,b,c = rel.strip().split("\t")
        reduced_rel.append((int(a), int(b), c))
    reduced_rels = reduced_rel
    del reduced_rel 
    # linkslist = [[k for k in key.split("\t")]+[val] for key, val in linkslist.items()]
    # print(f"reduced_rels:{reduced_rels}")
    entity_heads = {eid:[] for _,eid in mention2entid.items()}
    #aggregate all mention embeddings to get entity_head node representation
    for mid, eid in mention2entid.items():
        entity_heads[eid].append(embeddings[mid])
    node2embeddings={}
    for i in range(0,len(nodes)):   
        try:
            node2embeddings[i] = np.mean(np.array(entity_heads[nodes[i]]), axis=0)
        except:
            nodestring = semtype2txt[nodes[i]] 
            if nodestring in string2emb:
                node2embeddings[i]= string2emb[nodestring]  
            else:
                tokens = autotokenizer(nodestring, return_offsets_mapping=False, return_tensors="pt").to(device)
                outputs = transformer(**tokens)
                hidden_states = outputs.last_hidden_state  # Shape: [batch_size, sequence_length, hidden_size]
                word_embeddings = hidden_states[0, :, :]
                node2embeddings[i] = word_embeddings.mean(dim=0)
                string2emb[nodestring] = node2embeddings[i]  
    eid2nodenum={}
    node2cui={}
    node2type={}    
    for nodenum in range(len(nodes)):
        eid2nodenum[nodes[nodenum]] =  nodenum #nodes[i]=eid; eid2nodenum[eid]=i
        # if nodes[nodenum] in entlist.keys():
        try:
            node2type[nodenum]=entlist[nodes[nodenum]]['type']
            node2cui[nodenum]=entlist[nodes[nodenum]]['cui']
        except:
            node2type[nodenum]=nodes[nodenum]
            node2cui[nodenum] =nodes[nodenum]
    semlinks = [(eid2nodenum[i], eid2nodenum[j], rel) for (i, rel, j) in edges]#(eid, 'T186', semtype), T186=isa#["lbpr", "T164", "patf"]
    templinks =[]
    # print(f"reduced_rels:{reduced_rels} linkslist:{linkslist}")
    templinks = [(eid2nodenum[i], eid2nodenum[j], rel) for (i, j, rel) in reduced_rels]  # "relations" include inconsistent rels #["1", "49", "SIMULTANEOUS"]
    embeddings_final = {i:node2embeddings[i] for i in range(len(nodes))}
    graph = {"node_types": {i:node2type[i] for i in range(len(nodes))},
            "node_features": {i:{"cui":node2cui.get(i, ""), 
                                #   "cui2vec": node2cuivec.get(i, []), 
                                "pubmedbert_emb":embeddings_final[i]} for i in range(len(nodes))},
            "edges": semlinks+templinks
            }
    graph = dict_to_networkx_with_sparse_features(graph)
    reduced_graph = {"entities":entlist, "reduced_temprels":reduced_rels, 'mention2entityid':mention2entid, 
                     'nodes': nodes, 'kg_edges':list(edges), 'json2nx-eid2nid':eid2nodenum}#also add linkslist for rprob
    return reduced_graph, (dct, graph)

def get_tkg(split_label, model, transformer, autotokenizer, df, configs, outdir):#, date_diff):
    # df = df.sort_values('NOTE_DATE')
    starttime = time.time()
    # id2instance = {}
    global string2emb
    nxdir = f"./{outdir}/nx/{split_label}"
    jsondir = f"./{outdir}/json/{split_label}"
    print(f"nxdir:{nxdir}")
    create_dir_if_not_exist(jsondir)
    create_dir_if_not_exist(nxdir)
    for i, row in df.iterrows():
        networkx_graphs=[]
        tkgs= []
        id = str(row['PATIENT_ID'])#+"_"+str(inst["ENCOUNTER_ID"])
        # dayshift = int(date_diff[date_diff.PATIENT_ID==int(id)]["Days diff"].values[0])
        if os.path.exists(f"{nxdir}/{id}.pickle"): continue
        else: print(f"Creating {i}: {id}")        
        try:    
            if configs['inference_data']=="mimic": 
                texts = literal_eval(row['input'])
                note_types = ['']*len(texts)
                dates = literal_eval(row['NOTE_DATE'])
            else: 
                texts =  row['NOTE_TEXT']
                note_types = row['NOTE_TYPE']
                dates = row['NOTE_DATE']
            for date, notetype, text in zip(dates, note_types,texts):
                if configs['inference_data']=="mimic": noteservice = ""
                else: noteservice = "\n "+ " Service:\n " + notetype2service[notetype]
                text = "Note Date :\n "+ date + noteservice + "\n "+text
                dct = date.split("-")
                # print(dct)
                dct = datetime(int(dct[0]), int(dct[1]), int(dct[2]))#2018-04-29
                # dct = dct - relativedelta(years=1) - timedelta(days=dayshift)
                # text ="Note Date :\n "+inst["NOTE_DATE"]+"\n"+" Service:\n "+notetype2service[inst["NOTE_TYPE"]]+"\n "+inst["NOTE_TEXT"]
                text = text.replace("\n", " ")
                text = re.sub(r' {2,}' , ' ', text)
                text = text.strip()
                tokenization = tokenize(autotokenizer, re.split(" ", text))
                print(f"      text length: {len(tokenization['tokens'])}")
                
                # Initialize inst_data
                inst_data = {'text': text, 'id': id, 'entities':[], 'interactions': []}
                data_inst = DataInstance(inst_data, id, text, tokenization, [], [], configs["max_tokens"])
                starttime_instance = time.time()
                with torch.no_grad():
                    preds = model.predict(data_inst)

                endpredtime = time.time()
                print(f"      Time for tkg extraction: {divmod(endpredtime-starttime_instance,3600)}")
                if len(preds['interactions'])>0:
                    reduced_graph, nxgraph = datainstance2file(preds, dct, transformer, autotokenizer)
                    print(f"      Time for normalization+reduction: {divmod(time.time()-endpredtime,3600)}")
                    tkgs.append(reduced_graph)
                    networkx_graphs.append(nxgraph)
                else:
                    print(f"No graph extracted for text:{preds['text']}")
            
            metadata = {'AIM_GROUP':row['AIM_GROUP'],'GENDER':row['GENDER'], 'RACE':row['RACE'], 'AGE_GROUP':row['AGE_GROUP']}
            if configs["inference_data"]=="mimic": 
                metadata['AGE_AT_END'] = row['AGE_AT_END']
            if configs["inference_data"]=="ui": 
                metadata['ETHNICITY'] = row['ETHNICITY']
                metadata['EARLIEST_DX_DATE'] = row['EARLIEST_DX_DATE']

            with open(f"{jsondir}/{id}.jsonl", 'w') as f:
                f.write(json.dumps(metadata) + '\n')   
                for item in tkgs:
                    # Convert each dictionary to a JSON string and write it to the file
                    f.write(json.dumps(item) + '\n') #'AIM_GROUP', 'GENDER', 'RACE', ETHNICITY', 'AGE_GROUP', 'EARLIEST_DX_DATE'   
            #save networkx graph data
            pickle.dump((metadata, networkx_graphs), open(f'{nxdir}/{id}.pickle', 'wb'))
            
        except torch.OutOfMemoryError as e:
            print(f"      Memory Error: Could not extract for row {i} ### id: {id} Exception: {e}")
            torch.cuda.empty_cache()
            gc.collect()

    print(f"Total time in processing {len(df)} rows: {divmod(time.time()-starttime,3600)}")

notetype2service={'General Eye Note': "Eye", 'Progress Notes':"Progress", 
                'Nutrition Note':"Nutrition", 'Family Medicine Note':"Family Medicine", 
                'Discharge Summary':"Discharge", 'Inpatient Progress Note':"Inpatient", 
                'History and Physical Note':"History and Physical", 
                'Emergency Department Note':"Emergency", 'Endocrinology Note':'Endocrinology', 
                'Outpatient Pharmacy Note':'Outpatient Pharmacy', 'Discharge Note':'Discharge',
                'Diet Instructions':'Dietitian', 'Specialty Pharmacy Services':'Specialty Pharmacy',
                'Diabetes Education':'Diabetes Education', 'ED Notes': 'Emergency', 'Dialysis Rounding':'Nephrology'}
    
if __name__ == "__main__":
    torch.cuda.empty_cache()
    gc.collect()
    
    print("Loading the model...") 
    configs = prepare_configs(f'{model_variant}.pt', '../../pretrained')

    set_seed(configs['seed'])

    autotokenizer = AutoTokenizer.from_pretrained(configs['transformer'])
    transformer = AutoModel.from_pretrained(configs['transformer']).to(device)
    model = JointModel(configs, transformer)
    checkpoint = torch.load(os.path.join(configs["model_path"]), map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    
    print(f"Loading the data...{configs['inference_data']}")
    if configs['inference_data'] =="mimic":
        for split in ['test', 'train']:
            df = pd.read_csv(f"{configs['mimicdatapath']}{split}.csv")
            df.AIM_GROUP = df.AIM_GROUP.apply(lambda x: 1 if x=="yes" else 0)
            for label in [0,1]:
                get_tkg(f"{split}_{label}", model, transformer, autotokenizer, df[df.AIM_GROUP==label], configs, f"output/{model_variant}/{configs['inference_data']}")
    
    if configs['inference_data'] =="ui":

        df = pd.read_csv(f"{configs['uidatapath']}final_llama_filtered.csv")    
        
        for split in ['matched_test', 'train_undersampled']:#, 'val']:
            split_df= pd.read_csv(f"{configs['uidatapath']}{split}.csv")
            data = df[df.PATIENT_ID.isin(split_df.PATIENT_ID)]
            data.loc[:, 'NOTE_DATE'] = pd.to_datetime(data['NOTE_DATE'], errors='coerce').dt.date
            data.loc[:, 'NOTE_DATE'] = data['NOTE_DATE'].apply(lambda x: x.strftime("%Y-%m-%d"))
            data = data.sort_values('NOTE_DATE',  kind='stable')
            data = data.drop_duplicates(subset=['PATIENT_ID', 'NOTE_TEXT'], keep='first')#already no duplicates
            dic = {'PATIENT_ID':'first', 'NOTE_DATE':list, 'NOTE_TYPE':list,
                   'NOTE_TEXT':list, 'EARLIEST_DX_DATE':'min', 
                   'GENDER':'first', 'RACE':'first', 'ETHNICITY':'first', 'AGE_GROUP':'first', 
                   'AIM_GROUP':'first'}
            ex = data.groupby(['PATIENT_ID']).agg(dic)
            ex['NOTE_DATE'] = ex['NOTE_DATE'].apply(lambda x: x[-10:])
            # df.EARLIEST_DX_DATE = pd.to_datetime(df['EARLIEST_DX_DATE'], errors='coerce').dt.date
            for label in[0,1]:
                data = ex[ex.AIM_GROUP==label]    
                print(f"Extracting last 10 Tkg from {len(data.PATIENT_ID.unique())} patients.")  
                get_tkg(f"{split}_{label}", model, transformer, autotokenizer, data, configs, f"output/{model_variant}/{configs['inference_data']}")#, date_diff)
