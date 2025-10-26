import os
import pickle
import networkx as nx
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader
from const import *
import json
import pandas as pd
import numpy as np
import ast

device = torch.device(f'cuda:{torch.cuda.current_device()}' if torch.cuda.is_available() else 'cpu')
path = f"../extract_tkg/output/{config['trexmodel']}/{config['dataset']}/nx/split"
datapath = f"./data/{config['trexmodel']}/{config['dataset']}"

def load_pickle_files(directory, data):
    for filename in os.listdir(directory):
        if filename.endswith(".pickle"):
            file_path = os.path.join(directory, filename)
            with open(file_path, "rb") as f:
                (metadata, networkx_graphs) = pickle.load(f)
                data[filename.split(".")[0]] = (metadata, networkx_graphs)
    return data

def encode_metadata(metadata):
    if config['dataset'] == "ui":
        age_mapping = {'A': 0, 'M': 1, 'S': 2}
        gender_mapping = {'M': 0, 'F': 1}
        race_mapping = {'B': 0, 'W': 1, 'NI': 2} 
    else:
        age_mapping = {'Geriatric': 0, 'Middle': 1, 'Adult': 2, 'Pediatric':3}
        gender_mapping = {'M': 0, 'F': 1}
        race_mapping = {'BLACK/AFRICAN AMERICAN': 0, 'WHITE': 1, 'HISPANIC': 2, 'ASIAN':3, 'OTHER':4} 
    return torch.tensor([
        age_mapping[metadata['AGE_GROUP']],
        gender_mapping[metadata['GENDER']],
        race_mapping[metadata['RACE']]
    ], dtype=torch.float)

def load_cui2vec():
    cui2vec = {}
    embedding_columns = [f'V{x}' for x in range(1, CUI2VEC_DIM + 1)] 
    df = pd.read_csv(CUI2VEC_PATH)  # Assuming the CSV has columns: 'cui_name' and 'embedding'
    for _, row in df.iterrows():
        cui_name = row['cui']
        cui2vec[cui_name] = row[embedding_columns].values.astype(np.float32)
    return cui2vec

cui2vec = load_cui2vec()

def create_multidoc_graph(pid, networkx_graphs):
    """
    Combines multiple networkx graphs into a single multi-document graph.    
    Args:
        networkx_graphs: List of tuples (datetime, graph).
        node_data: dict_keys(['type', 'feature1', 'feature2'])
    Returns:
        A PyTorch Geometric Data object representing the multi-document graph.
    """
    combined_graph = nx.MultiDiGraph()
    head_nodes = []  # List of head nodes for sequential connections
    key_mapping = { 'type' : 'type',
                    'feature1' : 'cui_name',
                    'feature2' : 'embedding',
                    'doc_id':'doc_id'}
    # Identify head nodes and synonyms, and add original nodes and edges while assigning unique node ids across graphs
    node_cui_map = {}  # Maps cui to node id for cross-document synonym linking
    for idx, (dct, graph) in enumerate(networkx_graphs[-config['visits']:]):
        head_node_id = None # Check for head node by matching "cui"
        for node_id, node_data in graph.nodes(data=True):
            unique_node_id = f"{idx}_{node_id}"
            node_type = node_data["type"]
            node_cui = node_data.get('feature1', None)
            if node_cui in node_cui_map:
                node_cui_map[node_cui].append(unique_node_id)
            else:
                node_cui_map[node_cui] = [unique_node_id]
            if config['dataset'] == "ui" and head_node_id is None and node_cui and node_cui == dct.strftime("%Y-%m-%d"):  # Matching condition
                head_node_id = unique_node_id
                node_data['type'] = 'DCT'
            elif head_node_id is None and node_type=='DATE':#for mimic first date type is dct
                head_node_id = unique_node_id
                node_data['type'] = 'DCT'
            node_data["doc_id"] = idx  # same idx as in your loop
            combined_graph.add_node(unique_node_id, **{key_mapping[k]: v for k, v in node_data.items()})  # Preserve attributes
        if config['dataset'] == "ui" and head_node_id is None:
            raise ValueError(f"No matching head node found for document dated {dct} in pid:{pid}")
            # head_nodes.append((dct, head_node_id))
            # add edges connectig to dct
            # for node_id, node_data in graph.nodes(data=True):
            #     unique_node_id = f"{idx}_{node_id}"
            #     if head_node_id== unique_node_id: continue
            #     combined_graph.add_edge(unique_node_id, head_node_id, label = "dctedge")
        edge_exists={}
        for u, v, edge_attrs in graph.edges(data=True):
            u_unique = f"{idx}_{u}"
            v_unique = f"{idx}_{v}"
            edge_type = edge_attrs["label"]
            if edge_type=="AFTER":
                u_unique, v_unique = v_unique, u_unique
                edge_attrs["label"] = "BEFORE"            
            # if edge_type not in EDGE_TYPES: continue
            if (u_unique, v_unique) in edge_exists.keys(): continue #although reduced graph shouldn't have these relations any how
            edge_exists[(u_unique, v_unique)] = True
            combined_graph.add_edge(u_unique, v_unique, **edge_attrs)
    # Connect head nodes with appropriate temporal relation
    # last_dct_node=None
    if config['version']=='1':
    #     for i in range(len(head_nodes) - 1):
    #         dct1, node1 = head_nodes[i]
    #         dct2, node2 = head_nodes[i + 1]
    #         if dct1 < dct2:
    #             edge_type = "BEFORE" 
    #             # last_dct_node = node2
    #         elif dct1>dct2:
    #             dct1, node1, dct2, node2 = dct2, node2, dct1, node1
    #             edge_type = "BEFORE" 
    #         else: edge_type = "SIMULTANEOUS"
    #         combined_graph.add_edge(node1, node2, label=edge_type)
    #     # combined_graph.nodes[last_dct_node]['type'] = "Final_NODE"
    #     # Connect nodes with the same "cui" within same node types across documents
        for nodes in node_cui_map.values():
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    combined_graph.add_edge(nodes[i], nodes[j], label="SYNONYM")
    return combined_graph

def convert_to_pyg_data(nx_graph, edge_type_mapping):
    num_nodes = nx_graph.number_of_nodes()
    node_to_idx = {node: idx for idx, node in enumerate(nx_graph.nodes())}
    x = torch.zeros((num_nodes, BERT_EMB_DIM + CUI2VEC_DIM), dtype=torch.float32).to(device)
    doc_ids = []
    node_types = []
    for node in nx_graph.nodes():
        doc_ids.append(nx_graph.nodes[node]['doc_id'])
        node_types.append(nx_graph.nodes[node]['type'])  # e.g., 'DCT', 'event', etc.

    for i, (node, attrs) in enumerate(nx_graph.nodes(data=True)):
        bert_feature = torch.tensor(attrs["embedding"], dtype=torch.float32).to(device)
        if bert_feature.shape[0] < BERT_EMB_DIM:
            padding = torch.zeros(BERT_EMB_DIM - bert_feature.shape[0], dtype=torch.float32).to(device)
            bert_feature = torch.cat([bert_feature, padding], dim=0) 
        cui_name = attrs.get("cui_name")
        cui_feature = torch.tensor(cui2vec.get(cui_name, np.zeros(CUI2VEC_DIM)), dtype=torch.float32).to(device)
        if torch.isnan(cui_feature).any() or torch.isinf(cui_feature).any():
            print(f"[Warning] NaN or Inf in CUI feature for node {cui_name}, zeroing out")
            cui_feature = torch.zeros(CUI2VEC_DIM, dtype=torch.float32)
        
        full_feature = torch.cat([bert_feature, cui_feature], dim=-1)
        # current_size = full_feature.size(-1)
        x[i,:] = full_feature.to(device)

    edge_index_list = []
    edge_type_list = []
    edge_type_counter = 0
    temp_dict = {}
    for u, v, attrs in nx_graph.edges(data=True):
        edge_type = attrs["label"]
        if edge_type=="AFTER":
                u, v = v, u
                edge_type = "BEFORE"
        if (u,v) in temp_dict.keys(): continue
        temp_dict[(u,v)] = True
        u_idx = node_to_idx[u]
        v_idx = node_to_idx[v]
        edge_index_list.append([u_idx, v_idx])  
        edge_type_list.append(edge_type_mapping[edge_type])
    edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous().to(device)  # shape [2, num_edges]
    edge_type = torch.tensor(edge_type_list, dtype=torch.long).to(device)
    data = Data(x=x, edge_index=edge_index)
    data.edge_type = edge_type
    data.doc_id = torch.tensor(doc_ids, dtype=torch.long)   
    node_type_ids = [ALL_NODE_TYPES.index(nt) for nt in node_types]
    data.node_type = torch.tensor(node_type_ids, dtype=torch.long) 
    return data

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
        if "mimic" in config['dataset']:
            dates = ast.literal_eval(row['NOTE_DATE'])
            dates = dates[-config['NNOTES']:]
            l = noteswdates(l, dates)
        l = "\n\n".join(l)
        if config['use_dem']:
            if "mimic" in config['dataset']:
                dem_text = prepare_demhead_mimic(row)
            else:
                dem_text = row['dem_text']
            l = dem_text+"\n"+l
        l = "Case History:\n\n" +l
        return l
    except Exception as E:
        print(f"error parsing list: {E}")
        # print(row)

if __name__ == "__main__": 
    edge_type_mapping = {label: idx for idx, label in enumerate(ALL_EDGE_TYPES)}
    print(edge_type_mapping)
    # train_text_df = pd.read_csv(f"/home/rchatu2@AD/LLM/data/{config['dataset']}/train_undersampled.csv")
    # train_text_df['input'] = train_text_df.apply(noteeval, axis = 1)  
    # pid_to_text = dict(zip(train_text_df['PATIENT_ID'], train_text_df['input']))
    # test_text_df = pd.read_csv(f"/home/rchatu2@AD/LLM/data/{config['dataset']}/matched_test.csv")
    # test_text_df['input'] = test_text_df.apply(noteeval, axis = 1)  
    # pid_to_text.update(dict(zip(test_text_df['PATIENT_ID'], test_text_df['input'])))
    # print(pid_to_text.keys())
    for split in ["train", "test"]:#"val", "matched_test", "train_undersampled"]:#, "matched_test"]  
        print(split)
        data_label ={}
        processed_data=[]
        data_label = load_pickle_files(path.replace("split", split)+"_0", data_label)
        data_label = load_pickle_files(path.replace("split", split)+"_1", data_label)
        for pid, (metadata, networkx_graphs) in data_label.items():
            nx_graph = create_multidoc_graph(pid, networkx_graphs)
            if len(nx_graph.nodes) == 0 or len(nx_graph.edges) == 0: 
                print(f"Excluding empty graph/no edge graph{pid}")
                continue
            pyg_data = convert_to_pyg_data(nx_graph, edge_type_mapping)
            del nx_graph
            pyg_data.pid = pid
            # pyg_data.text = pid_to_text[int(pid)]
            encoded_metadata = encode_metadata(metadata)  # #{'AIM_GROUP': 0, 'GENDER': 'F', 'RACE': 'B', 'ETHNICITY': 'N', 'AGE_GROUP': 'M'}
            pyg_data.y = torch.tensor(metadata['AIM_GROUP'], dtype=torch.long)  
            pyg_data.demdata = encoded_metadata             
            processed_data.append(pyg_data)
        torch.save(processed_data, f'{datapath}{config["visits"]}{split}{config["version"]}.pt')#1: all edge_types, 2: only temporal edge types
    