## 4-*- coding: utf-8 -*-
"""
1. Evaluate the model performance per language.
2. Evaluate performance per category during each epoch.

"""
import re
import json
import numpy as np
import pandas as pd

import evaluate
from sklearn.metrics import f1_score, accuracy_score
from sklearn.metrics import multilabel_confusion_matrix, classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

import matplotlib.pyplot as plt

def grouped_score(df, by, train_lang, lang_eval, col_to_eval, savepath, labels_map, model_name, plot):
    for dtype, dtype_df in df.groupby(by):
        print(f"\nEvaluation for {by if dtype else f'non-{by}'}")
        if not dtype:
            if train_lang != 'all':
                dtype_df = dtype_df[dtype_df['target_lang']==train_lang] 
        # print(dtype_df.shape)
        evaluation_display(y=dtype_df["final_annotation"], y_pred=dtype_df[f"{model_name}_prediction"],
                           savepath=savepath, labels_map=labels_map, model_name=f'{model_name}_eval{dtype}', 
                           plot=plot, by=by)
        
        # if language evaluation is required
        if lang_eval:
            for eval_lang, lang_df in dtype_df.groupby(col_to_eval):
                print(f"\n    Evaluation for language: {eval_lang}")
                # print(lang_df.shape)
                evaluation_display(y=lang_df["final_annotation"], y_pred=lang_df[f"{model_name}_prediction"],
                                   savepath=savepath, labels_map=labels_map, model_name=f'{model_name}_eval{eval_lang}',
                                   plot=plot, by=by)
        
def evaluation_display(y, y_pred, savepath, labels_map=None, model_name=None, plot=False, by=None):
    
    if labels_map is not None:
        labels_idx = [k for k,v in labels_map.items() if k in y.unique()]
        labels_name = [v for k,v in labels_map.items() if k in y.unique()]
    else:
        labels_idx = None
        labels_name = None
        
    f1_macro = f1_score(y, y_pred, labels=labels_idx, average='macro')
    f1_weighted = f1_score(y, y_pred, labels=labels_idx, average='weighted')
    acc = accuracy_score(y, y_pred)
    print(f"f1 macro: {f1_macro}\nf1 weighted: {f1_weighted}\nacc: {acc}") 

    # y_score = pred probabilityes
    # fpr, tpr, _ = roc_curve(y_test, y_score)
    # roc_display = RocCurveDisplay(fpr=fpr, tpr=tpr).plot()
        
    class_report = classification_report(y, y_pred, labels=labels_idx, target_names=labels_name, output_dict=True)
    # class_report = pd.DataFrame(class_report).transpose().round(2)
    
    cm = confusion_matrix(y, y_pred, normalize='true')
    cm = pd.DataFrame(cm).to_dict()
    print(f"classification report: {class_report}\nconfusion matrix: {cm}") 
    # cm = confusion_matrix(y, y_pred, labels=labels_idx, normalize='true')
    # cm = multilabel_confusion_matrix(y, y_pred)
    
    if plot:
        fig, ax = plt.subplots(figsize=(4,7))
        cm_disp = ConfusionMatrixDisplay(cm).plot(ax=ax, cmap='Blues', colorbar=False)
        c_bar = fig.add_axes([ax.get_position().x1+0.01, ax.get_position().y0, 0.05, ax.get_position().height])
        plt.colorbar(cm_disp.im_,  cax=c_bar)
        plt.show()

    result_dict = {'eval_by': by,
                   'model_name': model_name,
                   'f1_macro':f1_macro,
                   'f1_weighted': f1_weighted,
                   'accuracy': acc,
                   'class_report': class_report,
                   'confusion_matrix': cm}
    if savepath:
        with open(savepath.joinpath(f"evaluations.jsonl"), 'a', encoding="utf-8") as file:
            json.dump(result_dict, file, default=str)
            file.write('\n') 