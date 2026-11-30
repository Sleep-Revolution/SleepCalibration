import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import multiprocessing
from tsflex.features import FeatureCollection, FuncWrapper, MultipleFeatureDescriptors
from tsflex.features.integrations import tsfresh_settings_wrapper
from tsflex.processing.logger import logger

from yasa import bandpower
from scipy.stats import iqr, skew, kurtosis
import antropy as ant
from tsflex.processing import SeriesPipeline, SeriesProcessor
import logging
from scipy import signal
from yasa import bandpower

def wrapped_higuchi_fd(x):
    x = np.array(x, dtype="float64")
    return ant.higuchi_fd(x)

def wrapped_bandpowers(x, sf, bands):
    return bandpower(x, sf=sf, bands=bands).values[0][:-2]



def process_signals(**kwargs):
    ts_settings = kwargs.get("ts_settings",{
        "fft_aggregated": [
            {"aggtype": "centroid"},
            {"aggtype": "variance"},
            {"aggtype": "skew"},
            {"aggtype": "kurtosis"},
        ],
        "fourier_entropy": [
            {"bins": 2},
            {"bins": 3},
            {"bins": 5},
            {"bins": 10},
            {"bins": 30},
            {"bins": 60},
            {"bins": 100},
        ],
        "binned_entropy": [
            {"max_bins": 5},
            {"max_bins": 10},
            {"max_bins": 30},
            {"max_bins": 60},
        ],})
    ch_names = kwargs.get("ch_names",["EEG Fpz-Cz"])
    timedesc = kwargs.get("timedesc",ch_names)



    time_funcs = [
        np.std,
        iqr,
        skew,
        kurtosis,
        ant.num_zerocross,
        FuncWrapper(
            ant.hjorth_params, output_names=["horth_mobility", "hjorth_complexity"]
        ),
        FuncWrapper(wrapped_higuchi_fd),
        ant.petrosian_fd,
        ant.perm_entropy,
    ] + tsfresh_settings_wrapper(ts_settings)


    time_feats = MultipleFeatureDescriptors(
        time_funcs,
        timedesc,
        windows=["30s", "60s", "90s"],
        strides="30s",
    )
    # Set up logging
    logger.setLevel(level=logging.ERROR)
    feature_collection = FeatureCollection([time_feats])


    # eegbanpass = SeriesProcessor(
    #     function=cheby,
    #     series_names=chFilter,
    #     cutoff = 0.3,
    #     fs=fs,
    # )


    return feature_collection


def featureExtraction_perfile(data,annotations,psg_file,h,feature_collection):
    
    df_feats = feature_collection.calculate(
                        data, return_df=True, window_idx="begin",show_progress=False
                    ).astype("float32")
    df_feats = df_feats.merge(
        annotations, left_index=True, right_index=True
    )

    df_feats["psg_file"] = psg_file
    df_feats["patient_id"] = str(h)
    
    return df_feats

def featureExtraction(data,annotations,psg_files,h,feature_collection):
    

    # Add the 30s features from the minute before and the minute after the epoch (= current sample of 30s) to the epoch
    feats_30s = [f for f in df_feats.columns if "w=30s" in f]
    feats_60s = [f for f in df_feats.columns if "w=1m_" in f]
    feats_90s = [f for f in df_feats.columns if "w=1m30s" in f]

    dfs = []
    for psg_file in psg_files:
        subdata = data[psg_file]


        sub_df = featureExtraction_perfile(data,annotations,psg_file,h,feature_collection)

        sub_df = sub_df.merge(
            sub_df[feats_90s].shift(1).add_suffix("_shift=30s"),
            left_index=True,
            right_index=True,
        )
        sub_df = sub_df.drop(columns=feats_90s)

        sub_df = sub_df.merge(
            sub_df[feats_60s].shift(1).add_suffix("_shift=30s"),
            left_index=True,
            right_index=True,
        )

        sub_df = sub_df.merge(
            sub_df[feats_30s].shift(2).add_suffix("_shift=1m"),
            left_index=True,
            right_index=True,
        )
        sub_df = sub_df.merge(
            sub_df[feats_30s].shift(1).add_suffix("_shift=30s"),
            left_index=True,
            right_index=True,
        )
        sub_df = sub_df.merge(
            sub_df[feats_30s].shift(-1).add_suffix("_shift=-30s"),
            left_index=True,
            right_index=True,
        )
        sub_df = sub_df.merge(
            sub_df[feats_30s].shift(-2).add_suffix("_shift=-1m"),
            left_index=True,
            right_index=True,
        )
        # Save the features to a CSV file
        