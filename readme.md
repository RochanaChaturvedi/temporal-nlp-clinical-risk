# Early Risk Prediction with Temporally and Contextually Grounded Clinical Language Processing

This repository contains the replication code for the paper:  
**Early Risk Prediction with Temporally and Contextually Grounded Clinical Language Processing**

---

## Repository Structure
```disease_progression/
├── data/ # All data files here
├── pretrained/ # Store pretrained models and embeddings
│ └── llama3.1-8b/ # optional (if using huggingface link, modify config files)
│ └── llama3.2-1b/ #optional (if using huggingface link, modify config files)
| └── biomedbert/ #optional (if using huggingface link, modify config files)
├── hitgnn
│ ├── extract_tkg/ # Temporal graph extraction
│ ├── dynamic_gnn/ # Temporal GNN training/inference
├── LLM # LLM modules
│ └── fine-tune-reasoner
│ └── inference
│ └── verifier
└── environment.yml # Conda environment configuration
```
---

## Installation

1. Install MetaMap in the `metamap/` directory.  
2. Add data files to the `data/` directory.  
3. Add pretrained models and embeddings to the `pretrained/` directory, including:
   - `graphtrex.pt`
   - `spantrex.pt`
   - `cui2vec_embeddings.bin` # KG embeddings from https://github.com/r-mal/umls-embeddings
   - (Optional) `biomedbert/`, `llama3.1-8b/`, `llama3.2-1b/` Otherwise, modify model paths in the configuration files to use huggingface endpoints.
4. Create and activate the environment:
   Modify prefix in environment.yml: /home/.conda/envs/ to your conda path 
   conda env create -f environment.yml
   conda activate env_dp
   
## Using HiTGNN
I. Extract Temporal Graphs
   - cd extract_tkg 
   - If using GraphTREx, modify the following files:
     - extract.py: model_variant = 'graphtrex'
	 - configs/basic.conf
	   USE_GNN = True
       model_path = "../../pretrained_tkg/graphtrex.pt"
   - Run the extraction (GPU recommended): python extract.py

II. Run Dynamic GNN
   - cd ../dynamic_gnn
   - Modify hyperparameters in const.py as needed; for example, if using GraphTREx change 'trexmodel': 'graphtrex'
   - Prepare data: python data.py
   - Train and evaluate: python trainer.py (Use GPU for faster inference.)

## LLM Models
   - cd disease_progression/LLM
   - Prepare input data for LLM: python inference/prepare_input.py
   
I. Reasoner
   - cd inference
   - Run Inference (No Fine-Tuning): python run_inference_prob.py
   - Edit config.py to set: data path, model version, number of runs (for example, 'runs': 5), etc.
   
II. Fine-Tuned Reasoner
   - cd fine-tune-reasoner
   - python finetune.py
   - For inference with the fine-tuned model: python inference.py
   - Modify configs.py as needed.
   
III. ReVeAL Pipeline
   - cd inference; run inference.py with I, 5 times on the training set with larger model
   - cd verifier
   - Generate verifier data: python create_verifier_data.py
   - Fine-tune the verifier (a smaller model): python finetune.py
   - For inference: prepare reasoning traces (10 per test sample) using I, then run: python verifier_inference.py
