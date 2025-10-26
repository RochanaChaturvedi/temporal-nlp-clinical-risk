from torch_geometric.loader import DataLoader as PyGDataLoader
import torch, time, numpy as np, random, pandas as pd
from models import BinaryGraphClassifier, HierarchicalCNNLSTMClassifier#, stgraphTransformer
from const import *
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from collections import Counter
from torch.utils.data import random_split
from torch.utils.data import Subset
from sklearn.model_selection import train_test_split, StratifiedKFold

modelpath="./model"
datapath = f'./data/{config["trexmodel"]}/{config["dataset"]}/graph-only/'
model_save_path = f"{modelpath}/{config['trexmodel']}/{config['dataset']}/{config['gnn_fn']}{config['classifier']}_{config['visits']}{'_dem' if config['use_dem'] else ''}{config['version']}{config['embedding_mode']}"
save_csv_path = f"./output/{config['trexmodel']}/{config['dataset']}/{config['classifier']}_{config['gnn_fn']}{config['visits']}{'_dem' if config['use_dem'] else ''}{config['version']}{config['embedding_mode']}"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def set_seed(seed: int):
    random.seed(seed)  # Set Python random seed
    np.random.seed(seed)  # Set NumPy random seed
    torch.manual_seed(seed)  # Set PyTorch random seed for CPU
    torch.cuda.manual_seed(seed)  # Set PyTorch random seed for the current GPU
    torch.cuda.manual_seed_all(seed)  # Set PyTorch random seed for all GPUs
    torch.backends.cudnn.deterministic = True  # Make CUDA deterministic (slower)
    torch.backends.cudnn.benchmark = False  # Disable benchmark for reproducibility
set_seed(config['SEED'])
def adjust_tensor_dim(tensor):
    return tensor.view(-1, 1) if tensor.dim() == 1 else tensor

def get_pids(batch):
    pids = batch.pid
    if isinstance(pids, torch.Tensor):
        return pids.cpu().numpy().tolist()
    elif isinstance(pids, list) and isinstance(pids[0], torch.Tensor):
        return [pid.item() for pid in pids]
    return pids

def save_model_checkpoint(model, optimizer, epoch, val_f1, val_loss, path):
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'val_f1': val_f1,
        'val_loss': val_loss
    }, path)

def create_model():
    cls = BinaryGraphClassifier if config['classifier'] == 'gnn' else HierarchicalCNNLSTMClassifier
    return cls(
        in_channels=in_channels,
        hidden_channels=config['hidden_channels'],
        num_relations=num_relations,
        num_layers=config['num_layers'],
        use_dem=config['use_dem'],
        dropout=config['dropout']
    ).to(device)

def evaluate_model(model, loader, criterion, return_auc=False):
    model.eval()
    all_preds, all_probs, all_labels, all_pids = [], [], [], []
    total_loss = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            labels = adjust_tensor_dim(batch.y.float())
            out = adjust_tensor_dim(out)

            loss = criterion(out, labels)
            total_loss += loss.item()

            probs = torch.sigmoid(out)
            preds = (probs >= 0.5).float().cpu().numpy()

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            all_pids.extend(get_pids(batch))

    if return_auc:
        try:
            auc = roc_auc_score(np.array(all_labels).flatten(), np.array(all_probs).flatten())
        except:
            auc = 0.5
        return all_pids, all_labels, all_preds, total_loss, auc

    return all_pids, all_labels, all_preds, total_loss

def setup_optimizer_and_scheduler(model, num_training_steps):
    if config['optimizer'] == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=config['initial_lr'], momentum=config['momentum'])
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['initial_lr'], weight_decay=config['weight_decay'])

    warmup_steps = int(config['warmup_rate'] * num_training_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return max(0.0, (num_training_steps - step) / float(max(1, num_training_steps - warmup_steps)))

    if config['scheduler'] == 'lambda':
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=config['gamma'])

    return optimizer, scheduler

def train_model(model, train_loader, val_loader, criterion, num_epochs=10):
    num_training_steps = num_epochs * len(train_loader)
    optimizer, scheduler = setup_optimizer_and_scheduler(model, num_training_steps)

    best_val_f1 = 0.0
    best_val_loss = float('inf')
    best_model = None
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        all_preds, all_labels = [], []

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch)
            labels = adjust_tensor_dim(batch.y.float())
            out = adjust_tensor_dim(out)

            loss = criterion(out, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            probs = torch.sigmoid(out)
            preds = (probs >= 0.5).float().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

        train_f1 = f1_score(all_labels, all_preds, average='macro')
        print(f"Epoch {epoch+1}, Train Loss: {total_loss / len(train_loader):.4f}, F1: {train_f1:.4f}")

        _, val_labels, val_preds, val_loss, val_auc = evaluate_model(model, val_loader, criterion, return_auc=True)
        val_f1 = f1_score(val_labels, val_preds, average="macro")
        print(f"Val Loss: {val_loss / len(val_loader):.4f}, F1: {val_f1:.4f}, AUC: {val_auc:.4f}")
        
        if val_loss < best_val_loss:# or val_f1 > best_val_f1: 
            best_val_f1, best_val_loss = val_f1, val_loss
            save_model_checkpoint(model, optimizer, epoch, val_f1, val_loss, f"{model_save_path}.pt")
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= config['patience']:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if best_model:
        model.load_state_dict(torch.load(f"{model_save_path}.pt")['model_state_dict'])
    return model

def run_test_ensemble_with_ids(test_loader, model_paths, device='cuda'):
    all_fold_probs = []
    all_fold_preds = []
    pids = []
    labels = []

    for batch in test_loader:
        pids.extend(batch.pid if hasattr(batch, 'pid') else batch.patient_id)
        labels.extend(batch.y.cpu().numpy())

    for path in model_paths:
        model = create_model().to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()

        fold_probs = []
        fold_preds = []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                logits = model(batch)
                probs = torch.sigmoid(logits).squeeze().cpu().numpy()
                pred = (probs >= 0.5).astype(int)
                fold_probs.extend(probs)
                fold_preds.extend(pred)

        all_fold_probs.append(fold_probs)
        all_fold_preds.append(fold_preds)

    df = pd.DataFrame({
        "PATIENT_ID": pids,
        "AIM_GROUP": np.array(labels).flatten()
    })

    for i in range(len(model_paths)):
        df[f"fold{i}_prob"] = all_fold_probs[i]
        df[f"fold{i}_pred"] = all_fold_preds[i]
    df["gnn_mean_prob"] = np.mean(all_fold_probs, axis=0)
    df["gnn_pred"] = np.round(df["gnn_mean_prob"]).astype(int)
    report = classification_report(df['AIM_GROUP'], df["gnn_pred"] , digits=4, output_dict=False)
    print("\nClassification Report (Test Set Ensemble):")
    print(report)
    print(f'ROC_AUC:{roc_auc_score(df["AIM_GROUP"], df["gnn_mean_prob"])}')
    return df

def run_val_fold(path, val_loader, device='cuda'):
    """
    Run ensemble on a validation fold using all models *except* the one trained on that fold.
    Predictions from the excluded fold model are filled with NaN.
    """
    pids = []
    for batch in val_loader:
        pids.extend(batch.pid if hasattr(batch, 'pid') else batch.patient_id)

    model = create_model().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()

    fold_probs = []
    fold_preds = []

    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            logits = model(batch)
            probs = torch.sigmoid(logits).squeeze().cpu().numpy()
            pred = (probs >= 0.5).astype(int)
            fold_probs.extend(probs)
            fold_preds.extend(pred)

    df = pd.DataFrame({"PATIENT_ID": pids})
    df[f"prob"] = fold_probs
    df[f"pred"] = fold_preds
    return df

def prepare_data(config, datapath):
    print(config)
    print(ALL_NODE_TYPES)
    print(ALL_EDGE_TYPES)
    set_seed(config['SEED'])
    full_train_data = torch.load(f'{datapath}{config["visits"]}train{config["version"]}.pt')
    test_data = torch.load(f'{datapath}{config["visits"]}test{config["version"]}.pt') 
    if config['filter_edges']=='kg':
        keep_ids = torch.tensor([0, 1], device=device)# if torch.cuda.is_available() else 'cpu')
        for  split in [full_train_data, test_data]:
            for data in split:
                mask = (data.edge_type.unsqueeze(1) == keep_ids).any(dim=1)  # mask for edge_type ∈ {0, 1}
                data.edge_index = data.edge_index[:, mask]
                data.edge_type = data.edge_type[mask]
                if config['keep_nodes']:
                    keep_node_ids = torch.arange(11, device=device) #filter out/remove semantic nodes too--all after 10
                    data.node_type = data.node_type.to(device)
                    valid_mask = torch.isin(data.node_type, keep_node_ids)
                    # Map old node indices to new compact indices
                    old_to_new = -torch.ones(valid_mask.size(0), dtype=torch.long, device=device)
                    old_to_new[valid_mask] = torch.arange(valid_mask.sum(), device=device)
                    data.x = data.x[valid_mask]
                    data.doc_id = data.doc_id.to(device)
                    data.doc_id = data.doc_id[valid_mask]
                    data.node_type = data.node_type[valid_mask].to(device)
                    # Filter edges to keep only those between valid nodes
                    src, dst = data.edge_index
                    edge_node_mask = valid_mask[src] & valid_mask[dst]
                    data.edge_index = data.edge_index[:, edge_node_mask]
                    data.edge_type = data.edge_type[edge_node_mask]
                    # Reindex edges to match new compact node indices
                    data.edge_index = old_to_new[data.edge_index]
        
        num_relations = 2
    elif config['filter_edges']=='temporal':
        DROP_EDGE_TYPES = torch.tensor([0, 1], device='cuda' if torch.cuda.is_available() else 'cpu')
        all_edge_types = []
        for split in [full_train_data, test_data]:
            for data in split:
                keep_mask = ~(data.edge_type.unsqueeze(1) == DROP_EDGE_TYPES).any(dim=1)
                all_edge_types.append(data.edge_type[keep_mask])
        all_edge_types = torch.cat(all_edge_types, dim=0)
        unique_types = all_edge_types.unique(sorted=True)
        remap_tensor = torch.full((unique_types.max().item() + 1,), -1, dtype=torch.long, device=unique_types.device)
        remap_tensor[unique_types] = torch.arange(len(unique_types), device=unique_types.device)
        for split in [full_train_data, test_data]:
            for data in split:
                keep_mask = ~(data.edge_type.unsqueeze(1) == DROP_EDGE_TYPES).any(dim=1)
                data.edge_index = data.edge_index[:, keep_mask]
                data.edge_type = data.edge_type[keep_mask]
                data.edge_type = remap_tensor[data.edge_type]
        # keep_node_ids = torch.arange(3, device=device)
        num_relations = len(ALL_EDGE_TYPES)-2
    elif config['filter_edges']=='remap':
        num_relations =3
        for  split in [full_train_data, test_data]:
            for data in split:
                data.edge_type = torch.where(data.edge_type == 0, 
                                                    torch.tensor(0, device=data.edge_type.device), 
                                                torch.where(
                                                    data.edge_type == 1, 
                                                        torch.tensor(1, device=data.edge_type.device), 
                                                    torch.tensor(2, device=data.edge_type.device)
                                                )
                                            )
    else:
        num_relations = len(ALL_EDGE_TYPES)
        if config['keep_nodes']:
            keep_node_ids = torch.arange(config['keep_nodes'], device=device) #filter out/remove semantic nodes
            for  split in [full_train_data, test_data]:
                for data in split:
                    data.node_type = data.node_type.to(device)
                    valid_mask = torch.isin(data.node_type, keep_node_ids)
                    # Map old node indices to new compact indices
                    old_to_new = -torch.ones(valid_mask.size(0), dtype=torch.long, device=device)
                    old_to_new[valid_mask] = torch.arange(valid_mask.sum(), device=device)
                    data.x = data.x[valid_mask]
                    data.doc_id = data.doc_id.to(device)
                    data.doc_id = data.doc_id[valid_mask]
                    data.node_type = data.node_type[valid_mask].to(device)
                    # Filter edges to keep only those between valid nodes
                    src, dst = data.edge_index
                    edge_node_mask = valid_mask[src] & valid_mask[dst]
                    data.edge_index = data.edge_index[:, edge_node_mask]
                    data.edge_type = data.edge_type[edge_node_mask]
                    # Reindex edges to match new compact node indices
                    data.edge_index = old_to_new[data.edge_index]
            
    labels = [int(data.y) if torch.is_tensor(data.y) else data.y for data in full_train_data]
    test_loader = PyGDataLoader(test_data, batch_size=config['batch_size'], shuffle=False)
    if config['embedding_mode'] == "bert":
        in_channels = BERT_EMB_DIM
    elif config['embedding_mode'] == "cui":
        in_channels = CUI2VEC_DIM
    elif config['embedding_mode'] == "both":
        in_channels = BERT_EMB_DIM + CUI2VEC_DIM
    
    print(f"num_relations: {num_relations}")
    return full_train_data, labels, test_loader, in_channels, num_relations

if __name__ == "__main__":  
    set_seed(config['SEED'])  
    full_train_data, labels, test_loader, in_channels, num_relations = prepare_data(config, datapath)
    if config['TRAIN']:
        skf = StratifiedKFold(n_splits=config['kfolds'], shuffle=True, random_state=config['SEED'])
        criterion = torch.nn.BCEWithLogitsLoss()
        val_loaders = []
        val_subsets = []
        for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
            print(f"\nFold {fold + 1}/3")
            train_data = Subset(full_train_data, train_idx)
            val_data = Subset(full_train_data, val_idx)
            val_subsets.append(val_data)
            train_loader = PyGDataLoader(train_data, batch_size=config['batch_size'], shuffle=True)
            val_loader = PyGDataLoader(val_data, batch_size=config['batch_size'], shuffle=False)
            val_loaders.append(val_loader)
            model = create_model()
            model = train_model(model, train_loader, val_loader, criterion, num_epochs=config['num_epochs'])
            torch.save(model.state_dict(), f"{model_save_path}model_fold{fold}.pt")

    # Run ensemble on test
    print("\nRunning ensemble on test set")
    test_start = time.time()
    model_paths = [f"{model_save_path}model_fold{f}.pt" for f in range(3)]
    test_df = run_test_ensemble_with_ids(test_loader, model_paths)
    test_time = round((time.time() - test_start) / 3600, 4)
    print(f"\nTest evaluation time: {test_time} hours")
    test_df.to_csv(f"{save_csv_path}_test.csv", index=False)
