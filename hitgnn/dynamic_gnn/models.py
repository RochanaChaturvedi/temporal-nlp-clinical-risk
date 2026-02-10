import pickle, ipdb
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
import torch_geometric.nn as pyg_nn
import torch.nn.functional as F
from torch_scatter import scatter_mean, scatter_max
from const import *
from torch_geometric.nn import global_mean_pool, global_max_pool
# from torch_geometric_temporal.nn import STConv
from torch_geometric.nn import RGCNConv, GATConv , SAGEConv
# if config['pool_node_type']:
#         self.node_type_attention = nn.Parameter(torch.randn(self.num_node_types))
#          if config['pool_node_type']:
#             print(batch.node_type.shape)
#             node_weights = (x * self.node_type_attention[batch.node_type]).sum(dim=1, keepdim=True)  # [num_nodes, 1]
#             node_weights = scatter_softmax(node_weights, inverse_indices, dim=0) 
#             x = x * node_weights
class BinaryGraphClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_relations, num_layers, use_dem, dropout):
        super().__init__()
        self.convs =  nn.ModuleList()
        self.num_layers = num_layers
        self.layer_norms = nn.ModuleList()
        self.num_relations=num_relations
        self.num_node_types = len(ALL_NODE_TYPES)        
        if config['gnn_fn'].upper() =="RGCN": 
            self.convs.append(RGCNConv(in_channels, hidden_channels, num_relations))
            self.layer_norms.append(nn.LayerNorm(hidden_channels))            
            for _ in range(1,num_layers):
                self.convs.append(RGCNConv(hidden_channels, hidden_channels, num_relations))
                self.layer_norms.append(nn.LayerNorm(hidden_channels))
        elif config['gnn_fn'].upper() =='GAT': 
            self.convs.append(GATConv(in_channels, hidden_channels))
            self.layer_norms.append(nn.LayerNorm(hidden_channels))            
            for _ in range(1,num_layers):
                self.convs.append(GATConv(hidden_channels, hidden_channels))
                self.layer_norms.append(nn.LayerNorm(hidden_channels))
        elif config['gnn_fn'].lower() =='graphsage':             
            self.convs.append(SAGEConv(in_channels, hidden_channels))
            self.layer_norms.append(nn.LayerNorm(hidden_channels))            
            for _ in range(1,num_layers):
                self.convs.append(SAGEConv(hidden_channels, hidden_channels))
                self.layer_norms.append(nn.LayerNorm(hidden_channels))
        else:
            print("Unsupported GNN Encoder...exiting")
            exit()
        self.dropout = dropout
        self.use_dem = use_dem        
        if self.use_dem:
            self.gender_emb = nn.Embedding(2, 8)  # F:0, M:1            
            if config['dataset']=="mimic":
                self.race_emb = nn.Embedding(5, 8)
                self.age_emb = nn.Embedding(4, 8) 
            else:
                self.race_emb = nn.Embedding(3, 8)    #B:0, W:1, NI:2            
                self.age_emb = nn.Embedding(3, 8)     # A:0, M:1, S:2            
            demdata_dim = 24 
        else:
            demdata_dim = 0        
        self.encoder_layer =  nn.LSTM(input_size=hidden_channels, hidden_size=hidden_channels//2,#num_layers=2,
                                        batch_first=True, dropout=dropout, bidirectional=True)
        if config['classifier']=='gnn':
            self.lin = nn.Linear(hidden_channels+demdata_dim, 1)

    def forward(self, batch):
        device = next(self.parameters()).device
        demdata = None
        if self.use_dem:
            demdata = batch.demdata
        x = batch.x.to(device)
        patient_ids = batch.batch.to(device)
        total_patients = patient_ids.max().item() + 1
        edge_index = batch.edge_index.to(device)
        edge_type = batch.edge_type.to(device)  
        # if config['filter_edges']:
        #     edge_mask = (edge_type == 0) | (edge_type == 1)
        #     edge_index = edge_index[:, edge_mask]
        #     edge_type = edge_type[edge_mask]   
        # if config['filter_nodes']:
        #     valid_mask = torch.isin(batch.node_type, torch.tensor(VALID_NODE_TYPES, device=device))
        #     x = x[valid_mask]
        #     inverse_indices = inverse_indices[valid_mask]   
        if config['embedding_mode'] == "bert":
            x = x[:, :BERT_EMB_DIM]
        elif config['embedding_mode'] == "cui":
            x = x[:, BERT_EMB_DIM:]
        elif config['embedding_mode'] == "both":
            pass  
        x_prev = None
        for i, (conv, norm) in enumerate(zip(self.convs, self.layer_norms)):
            if i > 0:  # Add residual connection after first layer
                x_res = x
                if config['gnn_fn'] =="RGCN": 
                    x = conv(x, edge_index, edge_type)
                else:
                    x = conv(x, edge_index)
                x = x 
                if config['add_res']:x+=x_res  # Residual connection
            else:
                if config['gnn_fn'] =="RGCN": 
                    x = conv(x, edge_index, edge_type)  
                else:
                    x = conv(x, edge_index)              
            x = norm(x)  # Layer normalization
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Pool nodes per document
        
        doc_ids = batch.doc_id.to(device) 
        visits_tensor = torch.tensor(config['visits'], device=device)
        combined_doc_ids = patient_ids * visits_tensor + doc_ids
        unique_doc_ids, inverse_indices = torch.unique(combined_doc_ids, return_inverse=True)
        num_docs = unique_doc_ids.size(0)
        # Compute document embeddings by averaging node features
        if config["pooling"] == "mean":
            doc_embeddings = scatter_mean(x, inverse_indices, dim=0, dim_size=num_docs)
        else:
            doc_embeddings, _ = scatter_max(x, inverse_indices, dim=0, dim_size=num_docs)
        doc_patient_ids = unique_doc_ids // config['visits'] 
        max_docs_per_patient = (doc_patient_ids.bincount()).max().item()
        doc_seq = torch.zeros(total_patients, max_docs_per_patient, x.size(1), device=device)
        doc_mask = torch.ones(total_patients, max_docs_per_patient, dtype=torch.bool, device=device)        
        # Organize documents by patient
        doc_indices = [[] for _ in range(total_patients)]
        for i, pid in enumerate(doc_patient_ids):
            doc_indices[pid.item()].append(i)
        for pid in range(total_patients):
            indices = doc_indices[pid]
            doc_seq[pid, :len(indices)] = doc_embeddings[indices]
            doc_mask[pid, :len(indices)] = False  
        seq_lengths = (~doc_mask).sum(1).cpu()
        packed_seq = nn.utils.rnn.pack_padded_sequence(doc_seq, seq_lengths, batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.encoder_layer(packed_seq)  
        h_forward = h_n[-2]  
        h_backward = h_n[-1]  
        x = torch.cat([h_forward, h_backward], dim=1)
        if self.use_dem and demdata is not None:
            demdata = torch.stack([data.demdata for data in batch.to_data_list()], dim=0).to(device)
            age_idx    = demdata[:, 0]
            gender_idx = demdata[:, 1]
            race_idx   = demdata[:, 2]
            age_idx = age_idx.unsqueeze(0) if age_idx.dim() == 0 else age_idx
            gender_idx = gender_idx.unsqueeze(0) if gender_idx.dim() == 0 else gender_idx
            race_idx = race_idx.unsqueeze(0) if race_idx.dim() == 0 else race_idx
            gender_emb = self.gender_emb(gender_idx.long())
            race_emb = self.race_emb(race_idx.long())
            age_emb = self.age_emb(age_idx.long())      
            dem_emb = torch.cat([gender_emb, race_emb, age_emb], dim=1) 
            x = torch.cat([x, dem_emb], dim=1)        
        # Final dropout and prediction
        if config['classifier']=='gnn':
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = self.lin(x)
        return x

class HierarchicalCNNLSTMClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_relations, use_dem, dropout):
        super().__init__()
        print("CLSTM classifier init")
        self.use_dem = use_dem
        self.dropout = dropout
        # 1D CNN for processing nodes as a "sentence"
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=config['cnn_kernel_size'], padding=config['cnn_kernel_size']//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=config['cnn_kernel_size'], padding=config['cnn_kernel_size']//2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # RNN for processing document sequences
        # self.rnn = nn.LSTM(
        #     input_size=hidden_channels,
        #     hidden_size=hidden_channels,
        #     num_layers=2,
        #     batch_first=True,
        #     dropout=dropout if 2 > 1 else 0,
        #     bidirectional=True
        # # )
        # self.rnn =  nn.LSTM(input_size=hidden_channels, hidden_size=hidden_channels//2,#num_layers=2,
        #                                 batch_first=True, dropout=dropout, bidirectional=True)
        self.rnn = nn.LSTM(input_size=hidden_channels,
                            hidden_size=hidden_channels,      # <-- NOT //2
                            num_layers=2,                     # <-- because checkpoint has l1 params
                            batch_first=True,
                            dropout=dropout,
                            bidirectional=True)
        # Define metadata encoders if using demographic data
        if self.use_dem:
            self.gender_emb = nn.Embedding(2, 8)  # F:0, M:1            
            self.race_emb = nn.Embedding(3, 8)    # B:0, W:1, NI:2            
            self.age_emb = nn.Embedding(3, 8)     # A:0, M:1, S:2            
            demdata_dim = 24  # 8 + 8 + 8
        else:
            demdata_dim = 0
        self.lin = nn.Linear(hidden_channels*2+demdata_dim, 1)
        # Output layer
        # self.lin = nn.Linear(hidden_channels * 2 + demdata_dim, 1)  # *2 for bidirectional

    def forward(self, batch): 
        print("clstm forward")
        device = next(self.parameters()).device      
        x = batch.x.to(device)
        patient_ids = batch.batch.to(device)
        total_patients = patient_ids.max().item() + 1
        doc_ids = batch.doc_id.to(device) 
        
        # Handle embedding mode selection
        if config['embedding_mode'] == "bert":
            x = x[:, :BERT_EMB_DIM]
        elif config['embedding_mode'] == "cui":
            x = x[:, BERT_EMB_DIM:]
        # elif config['embedding_mode'] == "both":
        #     pass  # use full x
        
        # Create combined document IDs to group nodes by document
        visits_tensor = torch.tensor(config['visits'], device=device)
        combined_doc_ids = patient_ids * visits_tensor + doc_ids
        unique_doc_ids, inverse_indices = torch.unique(combined_doc_ids, return_inverse=True)
        num_docs = unique_doc_ids.size(0)
        
        # Determine max # nodes per document
        max_nodes_per_doc = torch.bincount(inverse_indices).max().item()
        node_feat_dim = x.size(1)

        # Pad node features to shape (num_docs, max_nodes, feat_dim)
        node_seq = torch.zeros(num_docs, max_nodes_per_doc, node_feat_dim, device=device)
        node_mask = torch.ones(num_docs, max_nodes_per_doc, dtype=torch.bool, device=device)

        for i in range(num_docs):
            indices = (inverse_indices == i).nonzero(as_tuple=True)[0]
            node_seq[i, :len(indices)] = x[indices]
            node_mask[i, :len(indices)] = False

        # Apply 1D CNN over node embeddings
        node_seq = node_seq.permute(0, 2, 1)  # (num_docs, feat_dim, node_seq_len)
        cnn_out = self.cnn(node_seq)          # CNN -> (num_docs, out_channels, node_seq_len)
        doc_embeddings = F.adaptive_max_pool1d(cnn_out, 1).squeeze(-1)  # (num_docs, out_channels)

        # Prepare per-patient document sequences
        doc_patient_ids = unique_doc_ids // config['visits'] 
        max_docs_per_patient = doc_patient_ids.bincount().max().item()
        doc_seq = torch.zeros(total_patients, max_docs_per_patient, doc_embeddings.size(1), device=device)
        doc_mask = torch.ones(total_patients, max_docs_per_patient, dtype=torch.bool, device=device)

        doc_indices = [[] for _ in range(total_patients)]
        for i, pid in enumerate(doc_patient_ids):
            doc_indices[pid.item()].append(i)

        for pid in range(total_patients):
            indices = doc_indices[pid]
            doc_seq[pid, :len(indices)] = doc_embeddings[indices]
            doc_mask[pid, :len(indices)] = False

        # Pack and encode with RNN
        seq_lengths = (~doc_mask).sum(1).cpu()
        packed_seq = nn.utils.rnn.pack_padded_sequence(doc_seq, seq_lengths, batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.rnn(packed_seq)
        h_forward, h_backward = h_n[-2], h_n[-1]
        x = torch.cat([h_forward, h_backward], dim=1)

        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin(x)
        return x
