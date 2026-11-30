import pickle
import re
import scipy


import sys
import os
import json
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    cohen_kappa_score,
    log_loss,
)

# Remove siblings
def remove_siblings(data):
    filtered_data = []
    seen = set()
    for sublist in data:
        sorted_sublist = tuple(sorted(sublist))
        if sorted_sublist not in seen:
            seen.add(sorted_sublist)
            filtered_data.append(sublist)
    return filtered_data

def main(args):

    # PSG
    EEGs = ['C4-M1', 'C3-M2']
    EOGs = ['E1-M2']

    # One EEG channel
    exp1 = [[e] for e in EEGs+EOGs]

    # One EEG One EOG channels
    exp2 = [[e,eo] for e in EEGs for eo in EOGs]

    list_exp = [
        [exp1,["1S"]],
        ]

    event_id = {"sleep-wake":0,"sleep-n1":1,"sleep-n2":2,"sleep-n3":3,"sleep-rem":4}
    listcv = [str(cv) for cv in range(1)]

    datapath = "/data/"
    EEG1_EOG1 = ["C4-M1_E1-M2","C3-M2_E1-M2"]

    for cv in listcv:
        print("CV:",cv)
        files = [file for file in os.listdir(datapath) if file.endswith(f".csv")]
        for e,fileName in enumerate(files):
            # if fileName in file_invalid:
            #     continue
            # else:
            if e==0:
                datatmp = pd.read_csv(os.path.join(datapath,fileName))
                skip_cols = ["Unnamed: 0","psg_file", "label", "patient_id","Invalid"]
                feat_cols = [c for c in datatmp.columns if (c not in skip_cols)]
                
                datascaled = RobustScaler().fit_transform(datatmp[feat_cols].to_numpy())
                datascaled = pd.DataFrame(datascaled,columns=feat_cols)
                datatmp = pd.concat([datascaled,datatmp[skip_cols]],axis=1)
            else:
                tmp = pd.read_csv(os.path.join(datapath,fileName))
                datascaled = RobustScaler().fit_transform(tmp[feat_cols].to_numpy())
                datascaled = pd.DataFrame(datascaled,columns=feat_cols)
                tmp = pd.concat([datascaled,tmp[skip_cols]],axis=1)
                tmp = pd.read_csv(os.path.join(datapath,fileName))
                datatmp = pd.concat((datatmp,tmp))
        # datatmp = preprocess(datatmp)
        data = datatmp.copy()
        data.index = np.arange(data.shape[0])


        Xhypnodensity = {"_".join(exp[1]):{} for exp in list_exp}

        for exp in list_exp:
            chn = "_".join(exp[1])
            with open(os.path.join(f"/model/model_{chn}.pickle"),"rb") as f:
                modelload = pickle.load(f)
            
            
            for ss in event_id.keys():
                tmp = []
                eeg_flag=0
                eog_flag=0
                for ch in modelload[chn][ss].keys():
                    print(chn,ch,ss)
                    if chn == "1S":
                        #rename features prefix following the model
                        if ch in EEGs:
                            if eeg_flag==0:
                                allfeatures = [i for i in data.columns if ("EEG" in i) & ("EEG__2" not in i)]
                                eeg_flag=1
                                datatmp = data[allfeatures]
                                datatmp.rename(columns={i:i.replace("EEG",ch) for i in allfeatures},inplace=True)
                            else:
                                allfeatures = [i for i in data.columns if ("EEG__2" in i)]
                        
                                datatmp = data[allfeatures]
                                datatmp.rename(columns={i:i.replace("EEG__2",ch) for i in allfeatures},inplace=True)
                        elif ch in EOGs:
                            if eog_flag==0:
                                allfeatures = [i for i in data.columns if re.search("EOG",i)]
                                datatmp = data[allfeatures]
                                datatmp.rename(columns={i:i.replace("EOG",ch) for i in allfeatures},inplace=True)
                                eog_flag = 1
                        else:
                            continue
                        
                        datatmp = datatmp[modelload[chn][ss][ch]["model"][:-1].get_feature_names_out()].apply(lambda row: row.replace([np.inf, -np.inf], np.nan,))
                        tmp.append(modelload[chn][ss][ch]["model"].predict_proba(datatmp)[:,0])


                        modelload[chn][ss][ch]["model"]["classifier"].predict_proba(datatmp)

                    if chn == "1EEG_1EOG":
                        #rename features prefix following the model
                        if ch in EEG1_EOG1:
                            if eeg_flag==0:
                                allfeatures = [i for i in data.columns if (("EEG" in i) & ("EEG__2" not in i)) or ("EOG" in i)]
                                eeg_flag=1
                                datatmp = data[allfeatures]
                                datatmp.rename(columns={i:i.replace("EEG",ch.split("_")[0]) for i in allfeatures if "EEG" in i},inplace=True)
                                datatmp.rename(columns={i:i.replace("EOG",ch.split("_")[1]) for i in allfeatures if "EOG" in i},inplace=True)
                            else:
                                allfeatures = [i for i in data.columns if (("EEG__2" in i)) or ("EOG" in i)]
                                datatmp = data[allfeatures]
                                datatmp.rename(columns={i:i.replace("EEG__2",ch.split("_")[0]) for i in allfeatures if "EEG__2" in i},inplace=True)
                                datatmp.rename(columns={i:i.replace("EOG",ch.split("_")[1]) for i in allfeatures if "EOG" in i},inplace=True)
                        else:
                            continue
                        datatmp = datatmp[modelload[chn][ss][ch]["model"][:-1].get_feature_names_out()].apply(lambda row: row.replace([np.inf, -np.inf], np.nan,))
                        tmp.append(modelload[chn][ss][ch]["model"].predict_proba(datatmp)[:,0])


                tmp = np.concatenate((np.array(tmp).T,data["patient_id"].to_numpy()[np.newaxis].T),axis=1)
                Xhypnodensity[chn][ss] = tmp
                Xhypnodensity[chn]["names"] = list(modelload[chn][ss].keys())

        chn = "_".join(list_exp[0][1])
        ss = list(event_id.keys())[0]
        allIDS_ML = np.array([i[-1] for i in Xhypnodensity[chn][ss]])
        event_id = {"sleep-wake":0,"sleep-n1":1,"sleep-n2":2,"sleep-n3":3,"sleep-rem":4}

        modeldict = {"_".join(exp[1]):{ss:[] for ss in event_id.keys()} for exp in list_exp}
        allhypno = {"scorers":[],
                "MLModel":modeldict}

        dataall = data.copy()
        
        datamerged = pd.DataFrame()
        for exp in list_exp:
            chn = "_".join(exp[1])
            dataHypnodensity = pd.DataFrame()
            for ss in event_id.keys():

                tmpML = np.array([i[:(Xhypnodensity[chn][ss].shape[1]-1)] for i in Xhypnodensity[chn][ss]])

                tmpdatahypnopred = pd.DataFrame(1-tmpML,columns = [ss+"_"+chn+"_"+str(k) for k in range(Xhypnodensity[chn][ss].shape[1]-1)])
                dataHypnodensity = pd.concat([dataHypnodensity, tmpdatahypnopred],axis=1)

            dataall= pd.concat([dataall,dataHypnodensity],axis=1)
            from sklearn.metrics import classification_report
            pred = dataHypnodensity[[i+"_1S_1" for i in event_id.keys()]].to_numpy().argmax(1)
            print(classification_report(data["label"].to_numpy(),pred))

        for sri in np.unique(dataall.patient_id).astype(int):
            subsetall = dataall[dataall.patient_id==sri]

            os.makedirs(os.path.join("/results/f{args.nameModel}/"),exist_ok=True)
            subsetall.to_csv(os.path.join("/results/sleepedfX/",f"{sri}.csv"))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Train the model')
    parser.add_argument('--nameModel', type=str, help='Name of the model')
    parser.add_argument('--dataset_name', type=str, help='Path to the data')
    args = parser.parse_args()
    main(args)