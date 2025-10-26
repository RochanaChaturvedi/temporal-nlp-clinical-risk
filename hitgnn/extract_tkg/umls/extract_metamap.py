import os
from os.path import join
import pickle
from itertools import combinations
import json
from pymetamap import MetaMap
from sqlitedict import SqliteDict
import re
import pandas as pd

BASE_PATH = "umls/"
CACHE_DIR = "caches/"
UMLS_CONCEPTS_SQLITE = join(CACHE_DIR, 'umls_concepts.sqlite')
UMLS_EMBS = join(BASE_PATH, 'temporal_umls_emb.pkl')#'resources/umls_embeddings.pkl')
UMLS_SEMTYPES_FILE = join(BASE_PATH, 'umls_semtypes.txt')
UMLS_RELTYPES_FILE = join(BASE_PATH, 'umls_reltypes.txt')
UMLS_TEXT2GRAPH_FILE = join(BASE_PATH, 'text2graph.json')
UMLS_EMBS_SIZE = 50 # https://github.com/r-mal/umls-embeddings
METAMAP_PATH = '/home/rchatu2@AD/metamap/public_mm/bin/metamap20'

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
# I2B2_FILTERUMLS = [';', '1','2','3','4','5','6','7','8','9', 'a', 'm', 'at',
#                    'miss','he','by', '3 of', 'p', 'h', 'a 2', 'u', 'o', 
#                    'yes', 'ms', 'his', 'her', 'their', 'them', 'mr', 'man', 
#                    'she', 'dr', 'yo',  'mostly', 'do','in', 'an', 
#                    'most likely', 'to','unknown', 'chosen', 'report status', 'case', 'encouragement', 
#                    'met', #'relate','very well', 'moderate', 'effect','impact',
#                     # 'one', 'three','ml', 'kg','high','normal','presently','max','less','level','ranges',
#                     #  'lb','while', 'none', 'newly','very low', 'former', 'post', 'pre', 'past',
#                     #  'history', 'evidence', 'contributing', 'getting', 'details', 'well', 
#                     #  'full', 'was' 
#                      ] 
NODE = 'node'                                                                            

def create_dir_if_not_exist(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)

conceptlist={}
edgetypes = set(['T186'])
def umls_search_concepts(doc, filtered_types = MM_TYPES):
    create_dir_if_not_exist(CACHE_DIR)
    cache_used, api_called = 0, 0
    sqlitedict = SqliteDict(UMLS_CONCEPTS_SQLITE, autocommit=True)
    #for doc_idx, doc in docs.items():
    if doc in sqlitedict:
        # Use cache
        cache_used += 1
        raw_concepts = sqlitedict[doc]
    else:
        #Using MetaMAP API
        api_called += 1
        METAMAP = MetaMap.get_instance(METAMAP_PATH)
        #print(METAMAP_PATH)
        raw_concepts, error = METAMAP.extract_concepts([doc], [0])
        #print(raw_concepts)
        if error is None:
            sqlitedict[doc] = raw_concepts
        else:
            print(error)
            raise
    # Processing raw concepts
    processed_concepts = []
    for concept in raw_concepts:
        should_skip = False
        # Semantic Types
        if 'ConceptAA' in str(type(concept)):
            #print('Skipped ConceptAA')
            continue
        semtypes = set(concept.semtypes[1:-1].split(','))
        if len(semtypes.intersection(filtered_types)) == 0: continue # Skip
        semtypes = list(semtypes); semtypes.sort()
        # Offset Locations
        raw_pos_info = concept.pos_info
        raw_pos_info = raw_pos_info.replace(';',',')
        raw_pos_info = raw_pos_info.replace('[','')
        raw_pos_info = raw_pos_info.replace(']','')
        pos_infos = raw_pos_info.split(',')
        for pos_info in pos_infos:
            start, length = [int(a) for a in pos_info.split('/')]
            start_char = start - 1
            end_char = start+length-1
            # Heuristics Rules
            concept_text = doc[start_char:end_char]
            # if concept_text.lower() in I2B2_FILTERUMLS: continue
            if not re.search('[a-zA-Z]', concept_text): continue
            # Update processed_concepts
            processed_concepts.append({
               'cui': concept.cui, 'semtypes': semtypes,
               'start_char': start_char, 'end_char': end_char
            })
            conceptlist[concept.cui]=concept_text
    # search_results.append({
        # 'doc_idx': doc_idx, 'concepts': processed_concepts
    # })
    sqlitedict.close()
    return processed_concepts, {'cache_used': cache_used, 'api_called': api_called}

def get_rel_triples():
  if os.path.exists(join(BASE_PATH, "umls_rel_dict.pkl")):
    with open(BASE_PATH+"umls_rel_dict.pkl", "rb") as file:
      rel_triples = pickle.load(file)
  else:
    rel_triples = {}
    with open(BASE_PATH+"umls_rels.txt", "r") as file:
      triples = [(line.rstrip().split("|")) for line in file]
   
    for triple in triples:
        print(triple)
        if (triple[0], triple[2]) in rel_triples:
          rel_triples[(triple[0], triple[2])].append(triple[1])#set the rel between a pair of entities
        else:
          rel_triples[(triple[0], triple[2])] = [triple[1]]
    with  open("umls_rel_dict.pkl",  "wb") as file:
      pickle.dump(rel_triples, file, protocol=pickle.HIGHEST_PROTOCOL)
  return rel_triples

def create_umlsgraph():
  # raw_insts = []
  # insts = {}
  fp = 'final_data.csv'
  raw = pd.read_csv(fp)
  # print(raw.columns)
  # raw_insts.extend(raw["NOTE_TEXT"])
  print(len(raw))
  # for sno, inst in raw:
  #   text = inst
  #   if re.search('[a-zA-Z0-9]',text):
  #     insts[f'{inst["doc_key"]}_{sno}'] = text
  
  text2graph = {}  
  total, allc = set(), set()
  rel_triples = get_rel_triples()
  cui2embs = pickle.load(open(BASE_PATH+"temporal_umls_emb.pkl", 'rb'))#combines umls_embeddings from original github repo and lai-tuan's
  for i, row in raw.iterrows():
      if re.search('[a-zA-Z0-9]', row['NOTE_TEXT']):
        concepts = umls_search_concepts(row['NOTE_TEXT'], MM_TYPES)[0]#[0]['concepts']
        allc= allc.union([c['cui'] for c in concepts])
        # print(f'concepts: {concepts}')
        concepts_emb = [c for c in concepts if c['cui'] in cui2embs]
        total = total.union([c['cui'] for c in concepts_emb])
        # print(f'total: {total}')
        nodes = set()
        semtypes = set()
        edges = set()
        for concept in concepts:
          nodes.add(concept['cui'])
          semtypes.update(concept['semtypes'])
          edges.update([(concept['cui'], 'T186', semtype) for semtype in concept['semtypes']]) # 'T186' = 'isa' relation
        nodes = nodes.union(semtypes)
        for pair in list(combinations(semtypes, 2)):
          if pair in rel_triples:
            edges.update([(pair[0], rel, pair[1]) for rel in rel_triples[pair]]) 
      
        text2graph[row['NOTE_TEXT']]={'nodes':list(nodes), 'edges':list(edges)}
        if i%100:
          print(f"{i} rows completed")
  
  pickle.dump(text2graph, open("text2graph.pkl",  "wb"), protocol=pickle.HIGHEST_PROTOCOL)
  with open('text2graph.json', 'w', encoding='utf-8') as file:
    json.dump(text2graph, file)#, ensure_ascii=False)
  print(f"Total number of concepts is {len(allc)} and total concepts with embs is {len(total)}")
  print(f"No embeddings for {[conceptlist[cui] for cui in allc.difference(total)]}")

if __name__ == "__main__":
   create_umlsgraph()