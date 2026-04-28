"""
Author: NITI MISHRA
Adapted from: https://github.com/joseba-fdl/relational_embeddings
Date: May 10, 2025
"""

import os
import json
from pathlib import Path
import argparse
import re
import yaml
import time

from dotenv import load_dotenv

import numpy as np
import pandas as pd

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed, BitsAndBytesConfig
from huggingface_hub import login

from accelerate import init_empty_weights, load_checkpoint_and_dispatch

label_mappings = {"sick": "Likely ILI or COVID-19 Infection",
                  "general":"Not Related to ILI or COVID-19 Infection"
                 }

def map_labels(prediction, labels_map):
    
    prediction_match = re.search("prediction", prediction)
    if prediction_match is not None:
        clean_prediction = prediction[prediction_match.end():]        # get string after prediction match
        clean_prediction = clean_prediction.split(",")[0]             # split at comma and retain first item
        clean_prediction = re.sub(r'[^a-zA-Z]', '', clean_prediction) # get alphabets

        if clean_prediction in labels_map.keys():
            return labels_map[clean_prediction]
    else:
        return labels_map["general"]

# args
print('creating parser')
parser = argparse.ArgumentParser(description="Twitter ILI infection detection with LLMs")
parser.add_argument("--root", type=str, help="root directory where data and eval folders exists.")
parser.add_argument("--prompts_file", type=str, help="File containing prompt for LLM, stored inside prompts folder of root.")
parser.add_argument("--data_file", type=str, help="file name of data to load, stored inside data folder of root.")
parser.add_argument("--split_index_file", type=str, help="File containing split index of data, stored inside eval older of root.")
parser.add_argument("--config_file", type=str, help="File containing run configurations.")
parser.add_argument("--N", type=int, help="Number to index at.")
args = parser.parse_args()

ROOT = Path(args.root)
PROMPTS_FILE = ROOT.joinpath(f"prompts/{args.prompts_file}")
DATA_FILE = ROOT.joinpath(f"data/{args.data_file}")
SPLIT_IDX_FILE = ROOT.joinpath(f"eval/{args.split_index_file}")
CONFIG_FILE = ROOT.joinpath(args.config_file)
N_ROW = int(args.N) - 1 # python index starts at 0

CACHE = ROOT.joinpath(f".cache")
if "LLM" not in CONFIG_FILE.stem:
    CACHE = CACHE.joinpath("llm_sm")
CACHE.mkdir(parents=True, exist_ok=True)

OUT = ROOT.joinpath(f"eval/{PROMPTS_FILE.stem}")
OUT.mkdir(parents=True, exist_ok=True)

# load config
with open(CONFIG_FILE, "r") as f:
    CONFIG = yaml.safe_load(f)

print(ROOT)
print(PROMPTS_FILE)
print(DATA_FILE)
print(SPLIT_IDX_FILE)
print(CACHE)
print(OUT)
print(CONFIG)
print(N_ROW)

# load prompt
with open(PROMPTS_FILE, 'r') as file:
    # prompt = file.read().rstrip()
    prompt = file.read().replace('\n', ' ')
print(prompt)

# load data
data = pd.read_csv(DATA_FILE)

split_idx = pd.read_json(SPLIT_IDX_FILE)
test_idx = split_idx.loc['test_idx','all']
test_data = data.iloc[test_idx,]
test_data = test_data[test_data['original']]
test_data = test_data.iloc[N_ROW:,:]

tweets = test_data['tweet'].tolist()
targets = test_data['final_annotation'].apply(lambda x:1 if x[0]=='3' else 0).tolist()
labels = list(set(targets))
print(labels)

# load model
load_dotenv()
print(os.environ.get)
login(token=os.environ.get("TOKEN")) # use .env file
MODELS = CONFIG['MODELS']

for MODEL_ID in MODELS:
    start_time = time.time()
    print(MODEL_ID)
    model_name = MODEL_ID.split('/')[-1]
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=CACHE)
    tokenizer.pad_token_id = tokenizer.eos_token_id

    device = torch.device('cuda')
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, cache_dir=CACHE, torch_dtype=torch.bfloat16, device_map="auto", pad_token_id=0)#.to(device)
    
    set_seed(5)
    torch.set_float32_matmul_precision('high')

    predictions = []
    for twt, trg in zip(tweets, targets):
        
        # add tweet to the prompt to prepare model input
        if 'shot' in PROMPTS_FILE.stem:
            revised_prompt = prompt.replace("{{TWEET}}", twt)
        else:
            revised_prompt = prompt.format(text=twt) #, target=trg)

        # generate model output    
        inputs = tokenizer([revised_prompt], return_tensors="pt").to(device)
        outputs = model.generate(**inputs, pad_token_id=tokenizer.eos_token_id, max_new_tokens=CONFIG['MAX_NEW_TOKENS'], 
                                    return_dict_in_generate=True, output_scores=True, temperature=CONFIG['TEMPERATURE'])                                        
        input_length = 1 if model.config.is_encoder_decoder else inputs.input_ids.shape[1]
        generated_tokens = outputs.sequences[:, input_length:]

        # obtain predictions from model output
        answer = tokenizer.decode(generated_tokens[0], skip_special_tokens=True)
        pred = map_labels(answer, label_mappings)
        predictions.append( (pred,answer) )

        # save
        with open(OUT.joinpath(f"{model_name}_predictions.jsonl"), 'a', encoding="utf-8") as file:
            json.dump({'prediction':pred, 'answer':answer}, file, default=str)
            file.write('\n')
        # print(f"Answers:   {answers}")
        # print(f"Prediction: {pred}")
        # print(pred)
    
    print(f"Execution time (in secs){time.time() - start_time}")