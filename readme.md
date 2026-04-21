# Early Risk Prediction with Temporally and Contextually Grounded Clinical Language Processing

This repository contains the replication code for the paper:  
**Early Risk Prediction with Temporally and Contextually Grounded Clinical Language Processing** (accepted at TACL)

It introduces two complementary approaches for temporally and contextually grounded risk prediction from longitudinal clinical notes. First, we introduce HIT-GNN, a hierarchical temporal graph neural network that integrates intra-note temporal event structure, inter-visit dynamics, and medical knowledge to model patient trajectories at fine-grained temporal resolution. Second, we propose REVEAL, a lightweight test-time framework that distills the reasoning of large language models into smaller fine-tuned verifier models, enabling faithful predictions alongside explanations and without requiring full-scale finetuning of larger models.

---

## Repository Structure
```disease_progression/
|── metamap/ path to MetaMap software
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

1. Install MetaMap in the `disease_progression/metamap/` directory.  
2. Add data files to the `disease_progression/data/` directory.  
3. Add pretrained models and embeddings to the `disease_progression/pretrained/` directory, including:
   - `graphtrex.pt` from [https://github.com/pbaghershahi/GraphTREX](https://aclanthology.org/2025.acl-long.1251/)
   - `spantrex.pt` from [https://aclanthology.org/2025.acl-long.1251/](https://aclanthology.org/2025.acl-long.1251/)
   - `cui2vec_embeddings.bin` # KG embeddings from [https://github.com/r-mal/umls-embeddings](https://github.com/r-mal/umls-embeddings)
   - (Optional) `biomedbert/`, `llama3.1-8b/`, `llama3.2-1b/` Otherwise, modify model paths in the respective configuration files to use huggingface endpoints.
4. Create and activate the environment:
   Modify prefix in environment.yml: /home/.conda/envs/ to your conda path 
   conda env create -f environment.yml
   conda activate env_temporal_dp
   
## Using HiTGNN
I. Extract Temporal Graphs
   - change directory to disease_progression/hitgnn/extract_tkg 
   - If using GraphTREx, modify the following files:
     - extract.py: model_variant = 'graphtrex'
	 - configs/basic.conf
	   USE_GNN = True
       model_path = "../../pretrained_tkg/graphtrex.pt"
   - Run the extraction (GPU recommended): python extract.py

II. Run Dynamic GNN
   - change directory to disease_progression/hitgnn/dynamic_gnn
   - Modify hyperparameters in const.py as needed; for example, if using GraphTREx change 'trexmodel': 'graphtrex'
   - Prepare data: python data.py
   - Train and evaluate: python trainer.py (Use GPU for faster inference.)

## LLM Models
   - change directory to disease_progression/LLM
   - Prepare input data for LLM: python inference/prepare_input.py
   
I. Reasoner
   - change directory to disease_progression/LLM/inference
   - Run Inference (No Fine-Tuning): python run_inference_prob.py
   - Edit config.py to set: data path, model version, number of runs (for example, 'runs': 5), etc.
   
II. Fine-Tuned Reasoner
   - change directory to disease_progression/LLM/fine-tune-reasoner
   - python finetune.py
   - For inference with the fine-tuned model: python inference.py
   - Modify configs.py as needed.
   
III. ReVeAL Pipeline
   - change directory to disease_progression/LLM/inference; run inference.py with I, 5 times on the training set with larger model
   - change directory to disease_progression/LLM/verifier
   - Generate verifier data: python create_verifier_data.py
   - Fine-tune the verifier (a smaller model): python finetune.py
   - For inference: prepare reasoning traces (10 per test sample) using I, then run: python verifier_inference.py

# Citation
If you find this code and data useful in your work, please cite:

@article{Chaturvedi2025EarlyRP,
  title={Early Risk Prediction with Temporally and Contextually Grounded Clinical Language Processing},
  author={Rochana Chaturvedi and Yue Zhou and Andrew D. Boyd and Brian T. Layden and Mudassir M. Rashid and Lu Cheng and Ali Cinar and Barbara Di Eugenio},  
  year={2025},  
  volume={abs/2511.22038},  
  url={[https://api.semanticscholar.org/CorpusID:283440917](https://arxiv.org/pdf/2511.22038)}
}
