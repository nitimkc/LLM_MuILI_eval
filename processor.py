## 4-*- coding: utf-8 -*-
"""
1. Process LLM output.

"""
import re
import json 

label_mappings = {"sick": "1. Likely ILI infection",
                  "general": "3. Not Related to ILI or COVID-19 Infection"
                 }
                 
def get_match(prediction, idx):
    matched = re.findall(r"\{(.*?)\}", prediction)
    if len(matched) > 0:
        return matched
    else:
        clean_prediction = prediction + '"}'
        matched = re.findall(r"\{(.*?)\}", clean_prediction)
        return matched 

def string_to_dict(matched):
    matched_list = matched.split('", ')
    matched_dict = {}
    for item in matched_list:
        splitted = item.split(': ')
        if len(splitted) <= 1:
            continue
        matched_dict[splitted[0].strip().replace('\"','')] = splitted[1].strip().replace('\"','')
    return matched_dict  
    
def json_converter(matched):
    matched = matched[:-1] if matched[-2:]=='""' else matched
    try:
        good_json = json.loads( "{" + matched + "}" )
        return good_json
    except:
        try:
            clean_matched = matched.replace("\\", "")
            good_json = json.loads( "{" + matched + "}" )
            return good_json
        except:
            out_dict = string_to_dict(matched)
            out_str  = json.dumps(out_dict)
            out_json = json.loads(out_str)
            return out_json
            
def clean_prediction(prediction, idx):
    clean_prediction = prediction.replace("\n", "")
    matched = get_match(clean_prediction, idx)
    if len(matched) > 0:
        try:
            clean_matched = matched[0].strip().rstrip(',').replace('“','').replace('”,','",').replace('" "', '" , "').replace('” "', '" , "')
            good_json = json_converter(clean_matched)
            return good_json
        except:
            clean_prediction = clean_prediction.replace("\\", "")
            matched = get_match(clean_prediction, idx)
            if len(matched) > 0:
                clean_matched = matched[0].strip().rstrip(',').replace('“','').replace('”,',',').replace('" "', '" , "').replace('” "', '" , "')
                good_json = json_converter(clean_matched)
                return good_json  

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
