import pandas as pd
import numpy as np
import src.utils.zoi as zoi
from edf_extract_transform_csv import featureExtraction
from sleepedfx import SleepEDFx

def load(**kwargs):
    pathdata = kwargs.get("pathdata","")
    
    kwargs = scorers.kwargs
    # Call the necessary methods or functions
    path_to_dataset = f"/data/{kwargs.get('dataset_name', 'SleepEDFX')}"
    features_extraction_bool = kwargs.get("features_extraction_bool",False)
    if features_extraction_bool:
        download_data_bool = kwargs.get("download_data_bool",False)
        scorers = SleepEDFx(download=download_data_bool,repo=path_to_dataset)
        id_files,signal_files,hypno_files = scorers.get_IDS(path_to_dataset)
        edf,hypno = scorers.loads(signal_files[0],hypno_files[0])

        featureExtraction(pathdata,**kwargs)
    return load_features(pathdata,**kwargs)

def load_features(pathdata,**kwargs):
    nameEns = kwargs.get("nameEns","")
    SleepStage = kwargs.get("SleepStage","")
    EnsembleFeatures = kwargs.get("EnsembleFeatures",True)
    SignalFeatures = kwargs.get("SignalFeatures",True)
    pathcv = kwargs.get("pathcv","")

    # Load the data
    data = pd.read_csv(pathdata)
    data = data.dropna()
    data = data.reset_index(drop=True)

    dataprocess = data.copy()
    dataprocess.dropna(inplace=True)
    dataprocess["psg_file"] = [str(int(''.join(filter(str.isdigit, i.split("/")[-2])) )) for i in dataprocess["psg_file"]]

    listsleepstage = ["sleep-wake","sleep-n1","sleep-n2","sleep-n3","sleep-rem"]

    S1ensemblem_wake = [k for k in dataprocess.columns if (nameEns in k)&(k.split("_")[0]==listsleepstage[0])]
    M = len(S1ensemblem_wake)


    array_ensembleparams = np.apply_along_axis(zoi.compute_c_alpha_a_b,1,dataprocess[S1ensemblem_wake].to_numpy()) 
    data_ensembleparams = pd.DataFrame(array_ensembleparams,columns = [f"{nameEns}__{SleepStage}__c",
                                                         f"{nameEns}__{SleepStage}__alpha",
                                                         f"{nameEns}__{SleepStage}__a",
                                                         f"{nameEns}__{SleepStage}__b"])
    data_ensembleparams[f"{nameEns}__{SleepStage}__mean"] = dataprocess[S1ensemblem_wake].mean(axis=1).to_numpy()
    data_ensembleparams[f"{nameEns}__{SleepStage}__std"] = dataprocess[S1ensemblem_wake].std(axis=1).to_numpy()
    data_ensembleparams["psg_file"] = dataprocess["psg_file"].to_numpy()
    data_ensembleparams["patient_id"] = dataprocess["patient_id"].to_numpy()
    data_ensembleparams[f"{SleepStage}_Raw"] = dataprocess[f"{SleepStage}_Raw"].to_numpy()


    #open CV 0 json
    import json
    with open(pathcv) as f:
        dataCV = json.load(f)




    listsleepstage = ["sleep-wake","sleep-n1","sleep-n2","sleep-n3","sleep-rem"]
    totalrow = 0
    XtrainEns = pd.DataFrame()
    XtrainS = pd.DataFrame()

    Ytrain = pd.DataFrame()

    featuresEnsemble = [i for i in data_ensembleparams.columns if i not in ["psg_file","patient_id","sleep-wake_Raw"]]

    EEGs = ['F4-M1', 'F3-M2', 'C4-M1', 'C3-M2', 'O1-M2', 'O2-M1']
    EOGs = ['E1-M2', 'E2-M1']

    ch = EEGs+EOGs
    featuresch = [i for i in dataprocess.columns if i.split("__")[0] in ch]

    for e,fileName in enumerate(dataCV["train_Names"]+dataCV["eval_Names"]):
        id_cv = fileName.split("/")[-1]

        subsetEns = data_ensembleparams[data_ensembleparams["psg_file"].isin([id_cv])]
        subsetch = dataprocess[dataprocess["psg_file"].isin([id_cv])]
        if EnsembleFeatures & SignalFeatures:
            XtrainEns = pd.concat((XtrainEns,subsetEns[featuresEnsemble]))
            XtrainS = pd.concat((XtrainS,subsetch[featuresch]))
        elif EnsembleFeatures:
            XtrainEns = pd.concat((XtrainEns,subsetEns[featuresEnsemble]))
        elif SignalFeatures:
            subset = pd.concat((subsetEns[featuresEnsemble],subsetch[featuresch]),axis=1)
            XtrainS = pd.concat((XtrainS,subset))

        Ytrain = pd.concat((Ytrain,subsetEns[[f"{SleepStage}_Raw"]]))

    if EnsembleFeatures & SignalFeatures:
        return [XtrainEns,XtrainS],Ytrain
    elif EnsembleFeatures:
        return [XtrainEns],Ytrain
    elif SignalFeatures:
        return [XtrainS],Ytrain