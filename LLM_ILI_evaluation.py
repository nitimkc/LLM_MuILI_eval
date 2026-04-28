
from pathlib import Path 
import argparse
import json

from datetime import datetime
import numpy as np
import pandas as pd

import evaluater
import processor

# args
print('creating parser')
parser = argparse.ArgumentParser(description="Twitter ILI infection detection with LLMs")
parser.add_argument("--root", type=str, help="root directory where data and eval folders exists.")
parser.add_argument("--prompts_file", type=str, help="Prompt file name without extension, where predictons are saved")
parser.add_argument("--data_file", type=str, help="file name of data to load, stored inside data folder of root.")
parser.add_argument("--split_index_file", type=str, help="File containing split index of data, stored inside eval older of root.")
args = parser.parse_args()

ROOT = Path(args.root)
PROMPTS_FILE = args.prompts_file
DATA_FILE = ROOT.joinpath(f"data/{args.data_file}")
SPLIT_IDX_FILE = ROOT.joinpath(f"eval/{args.split_index_file}")

EVAL = ROOT.joinpath("eval")
files = list(EVAL.joinpath(PROMPTS_FILE).glob("*.jsonl"))
print(files)
OUT = files[0].parent.joinpath("cleaned")
OUT.mkdir(parents=True, exist_ok=True)

# load data
data = pd.read_csv(DATA_FILE)

split_idx = pd.read_json(SPLIT_IDX_FILE)
test_idx = split_idx.loc['test_idx','all']
test_data = data.iloc[test_idx,]
test_data = test_data[test_data['original']]

# ground truth
y = test_data['final_annotation']#.apply(lambda x:1 if x[0]=='3' else 0)
labels_map = {v:k for k,v in zip(range(len(np.unique(y))), np.unique(y))}

for file in files:
    # if (file.is_file()) and ('72B' in file.stem):
    if file.is_file():

        # for predictions of each model
        model_name = file.stem.split('_')[0]
        print(model_name)
        df = pd.read_json(file, lines=True, encoding='utf-8')
        
        # clean LLM output
        df.columns = ['old_prediction', 'answer']
        df['clean_prediction'] = df['answer'].apply(processor.clean_prediction, idx=None)
        print(sum(df['clean_prediction'].isna()))
        
        df_exploded = pd.json_normalize(df['clean_prediction'])    
        df = pd.concat([ df[['answer']], df_exploded[['prediction', 'explanation']]], axis=1)
        df['GS_prediction'] = df['prediction'].map(processor.label_mappings).fillna(processor.label_mappings['general'])
        print(sum(df['GS_prediction'].isna()))
        
        df = df[['GS_prediction', 'prediction', 'explanation', 'answer']]
        df.to_json(OUT.joinpath(f"{model_name}_answer.jsonl"), orient='records', lines=True, force_ascii=False)
            
        # evaluation data
        test_df = test_data.copy()
        test_df[f"{model_name}_prediction"] = df['GS_prediction'].values
        print(sum(test_df[f"{model_name}_prediction"].isna()))
        # model predictions
        y_pred = test_df[f"{model_name}_prediction"]#.apply(lambda x:1 if x[0]=='3' else 0)
        
        # evaluation scores
        evaluater.grouped_score(test_df, by='original', train_lang='all', lang_eval=True, col_to_eval="lang", 
                      savepath=OUT, labels_map=labels_map, model_name=model_name, plot=False)