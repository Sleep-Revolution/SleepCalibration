# BEGIN: 4f7c8d2b3c4a
import os
from bs4 import BeautifulSoup
import requests
import pandas as pd
from tqdm import tqdm
import scipy.io as sio
import mne
import numpy as np
from typing import List,Iterator,Dict,Any,Union
from ray.data.block import Block
from ray.data.datasource import FileBasedDatasource, RowBasedFileDatasink
import re 
import io




class SleepEDFx():
    def __init__(self, urlFront='https://physionet.org/content/sleep-edfx/1.0.0/sleep-cassette/',
                 urlServ = 'https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/',
                 repo = "/SleepEDFXData/",
                 download = False,**kwargs):
        self.IDS = None
        self.urlFront = urlFront
        self.urlServ = urlServ
        self.repo = repo
        self.kwargs = {**kwargs}
        if download:
            if not os.path.exists(repo):
                os.makedirs(repo)
                self.Download()
            else:
                files = os.listdir(repo)
                names_signal_detected = [file[:6] for file in files if file.endswith('.edf') and not file.endswith('hypno.edf')]
                names_hypno_detected = [file[:6] for file in files if file.endswith('.edf') and not file.endswith('signal.edf')]

                self.missingSignalFiles = [file for file in files_signal if file[:6] not in names_signal_detected]
                self.missingHypnoFiles = [file for file in files_hypno if file[:6] not in names_hypno_detected]

                if len(self.missingSignalFiles)>0 or len(self.missingHypnoFiles)>0:
                    download = input(f"Database incomplete, missing signal files {len(self.missingSignalFiles)},\n missing hypno files {len(self.missingHypnoFiles)}.\nDo you want to download the missing files? (y/n)")

                    if download.lower() == 'y':
                        self.Download()


            self.metadata.to_csv(os.path.join(self.repo, 'metadata.csv'), index=False)
            files_signal, files_hypno = self.getlistFiles()
            self.metadata = [[i,files[0],files[1]] for i,files in enumerate(zip(files_signal,files_hypno))]
            self.metadata = pd.DataFrame(self.metadata, columns=['id','signal','hypno'])

            self.ch_names = ['EEG Fpz-Cz', 'EOG horizontal', 'EMG submental']

        self.event_id = {
            "Sleep stage W": 1,
            "Sleep stage 1": 2,
            "Sleep stage 2": 3,
            "Sleep stage 3/4": 4,
            "Sleep stage R": 5,
        }
        self.annotation_desc_2_event_id = {
            "Sleep stage W": 0,
            "Sleep stage 1": 1,
            "Sleep stage 2": 2,
            "Sleep stage 3": 3,
            "Sleep stage 4": 3,
            "Sleep stage R": 5,
        }

    def getlistFiles(self,repo=None):
        if not os.path.exists(repo): 
            response = requests.get(self.urlFront)
            soup = BeautifulSoup(response.text, 'html.parser')
            filse_signal = []
            files_hypno = []
            for link in soup.find_all('a'):
                href = link.get('href')
                if not href is None:
                    if href.endswith('.edf'):
                        if href.endswith('Hypnogram.edf'):
                            files_hypno.append(href)
                        else:
                            filse_signal.append(href)
            return filse_signal, files_hypno
        else:
            files = os.listdir(repo)
            files_hypno = [file[:6] for file in files if file.endswith('.edf') and not file.endswith('Hypnogram.edf')]
            files_signal = [file[:6] for file in files if file.endswith('.edf') and not file in files_hypno]
            return files_signal, files_hypno

    def Download(self):
        if not os.path.exists(self.repo):
            os.makedirs(self.repo)

        if len(self.missingSignalFiles)>0 or len(self.missingHypnoFiles)>0:
            files_signal = self.missingSignalFiles
            files_hypno = self.missingHypnoFiles
        else:
            files_signal, files_hypno = self.getlistFiles()

        h = 0
        for file_signal,file_hypno in tqdm(zip(files_signal,files_hypno), total=len(files_signal)):
            if file_signal.split('-')[0][:6] == file_hypno.split('-')[0][:6]:
                
                filepath = os.path.join(self.repo, f"{file_signal.split('-')[0]}_signal.edf")
                self.get_recording(os.path.join(self.urlServ,file_signal+"?download"), filepath)
                filepath = os.path.join(self.repo, f"{file_hypno.split('-')[0]}_hypno.edf")
                self.get_recording(os.path.join(self.urlServ,file_hypno+"?download"), filepath)
                h += 1

    def get_recording(self,url, filename):
        response = requests.get(url)
        if not response.status_code == 200:
            raise Exception(f'Error: {response.status_code}')

        with open(filename, 'wb') as f:
            f.write(response.content)
    
    def load_signal(self,edfSignal_path):
        try:
            return mne.io.read_raw_edf(edfSignal_path,verbose=False)
        except:
            raise ValueError(f"Cannot open signal file: {edfSignal_path}")

    def load_hypno(self,edfHypno_path):
        try:
            hypno = mne.read_annotations(edfHypno_path)
        except:
            raise ValueError(f"Cannot open hypno file: {edfHypno_path}")
        # if len(hypno) == 0:
        #     try:
        #         hypno = mne.io.read_raw_edf(edfHypno_path, verbose=False)

        #     except:
        #         raise ValueError(f"Cannot open hypno file: {edfHypno_path}")

        return hypno
    
    def loads(self,edfSignal_path,edfHypno_path = None):
        edfSignal,events_ = self.preprocess(edfSignal_path,edfHypno_path = edfHypno_path)
        events_[events_[:,2] == 5,2] = 4
        return edfSignal,events_


    def preprocess(self,edfSignal_path,edfHypno_path = None):
        
        edfSignal = self.load_signal(edfSignal_path)
        if not edfHypno_path is None:
            edfHypno = self.load_hypno(edfHypno_path)
        # keep last 30-min wake events before sleep and first 30-min wake events after
        # sleep and redefine annotations on raw data
        if not edfHypno_path is None:
            edfHypno.crop(edfHypno[1]["onset"] - 30 * 60, edfHypno[-2]["onset"] + 30 * 60,verbose=False)
            edfSignal.set_annotations(edfHypno, emit_warning=False)

            events_, _ = mne.events_from_annotations(
                edfSignal, event_id=self.annotation_desc_2_event_id, chunk_duration=30.0, verbose=False
            )
            return edfSignal,events_
        else:
            return edfSignal,None
    
    def get_IDS(self,path_to_Dataset):
        if self.IDS is None:


            files = os.listdir(path_to_Dataset)
            signal_files = []
            hypno_files = []
            for file in files:
                if file.endswith('signal.edf'):
                    signal_files.append(os.path.join(path_to_Dataset, file))
                    
            for file in files:
                if file.endswith('hypno.edf'):
                    hypno_files.append(os.path.join(path_to_Dataset, file))


            if len(hypno_files) > 0:
                hypno_files = list(set(hypno_files))
                signal_files = list(set(signal_files))

                id_mapping = {os.path.basename(x).split("_")[0][:-1]: x for x in signal_files}
                signal_files = [id_mapping[os.path.basename(hID).split("_")[0][:-1]] for hID in hypno_files if os.path.basename(hID).split("_")[0][:-1] in id_mapping]
                hypno_files = [hID for hID in hypno_files if os.path.basename(hID).split("_")[0][:-1] in id_mapping]

                # Sort the signal_files and hypno_files based on the ID
                signal_files.sort(key=lambda x: int(os.path.basename(x).split("_")[0][2:-2]))
                hypno_files.sort(key=lambda x: int(os.path.basename(x).split("_")[0][2:-2]))

                IDShypno = [os.path.basename(file).split("_")[0][2:-2] for file in hypno_files]
                IDShypno.sort(key=lambda x: int(x))

                IDSsignal = [os.path.basename(file).split("_")[0][2:-2] for file in signal_files]
                IDSsignal.sort(key=lambda x: int(x))

                test = [IDSsignal[x][2:-2] == IDShypno[x][2:-2] for x in range(len(IDSsignal))]
                assert all(test), "The IDS in hypno_files and signal_files are not the same"

                assert IDSsignal == IDShypno, "IDS in hypno_files and signal_files are not the same"
                IDS = IDSsignal
                # Ensure the order of IDS in hypno_files and signal_files
                hypno_files = [file for file in hypno_files if os.path.basename(file).split("_")[0][2:-2] in IDS]
                signal_files = [id_mapping[os.path.basename(file).split("_")[0][:-1]] for file in hypno_files]

                
                IDS = [os.path.basename(file).split("_")[0] for file in signal_files]
                IDS = [str([int(num) for num in re.findall(r'\d+', file)][0]) for file in IDS]
                assert len(IDS)==len(signal_files)

                self.IDS = IDS
            self.signal_files_list = signal_files
            self.hypno_files_list = hypno_files
        
        return self.IDS,self.signal_files_list,self.hypno_files_list




class SleepEDFxRay(FileBasedDatasource):
    def __init__(self, pathEDFs: Union[str, List[str]],IDS:List[str],hypnos: List[str],verbose:bool=False):
        super().__init__(
            pathEDFs,
            file_extensions=["edf"],
        )

        self.IDS = IDS
        self.hypnos = hypnos

        self.event_id = {
            "Sleep stage W": 1,
            "Sleep stage 1": 2,
            "Sleep stage 2": 3,
            "Sleep stage 3/4": 4,
            "Sleep stage R": 5,
        }
        self.annotation_desc_2_event_id = {
            "Sleep stage W": 0,
            "Sleep stage 1": 1,
            "Sleep stage 2": 2,
            "Sleep stage 3": 3,
            "Sleep stage 4": 3,
            "Sleep stage R": 4,
        }

    def _read_stream(self, f: "pyarrow.NativeFile", path: str) -> Iterator[Block]:
        fileEDF =path
        import re
        ids = [int(num) for num in re.findall(r'\d+', fileEDF)][0]
        idh = [i for i in range(len(self.IDS)) if int(self.IDS[i]) == ids][0]
        fileHypno = self.hypnos[idh]
        # data = f.readall()
        import mne
        from ray.data._internal.delegating_block_builder import DelegatingBlockBuilder
        # edf = mne.io.read_raw_edf(f, preload=True,verbose=False)
        # data = f.readall()
        # edf = mne.io.read_raw_fif(io.BytesIO(data), preload=True,verbose=False)
        edf = self.load_signal(path)
        
        edfHypno = self.load_hypno(fileHypno)


        # keep last 30-min wake events before sleep and first 30-min wake events after
        # sleep and redefine annotations on raw data

        edfHypno.crop(edfHypno[1]["onset"] - 30 * 60, edfHypno[-2]["onset"] + 30 * 60,verbose=False)
        edf.set_annotations(edfHypno, emit_warning=False)

        events_, _ = mne.events_from_annotations(
            edf, event_id=self.annotation_desc_2_event_id, chunk_duration=30.0, verbose=False
        )
        events_[events_[:,2] == 5,2] = 4
        # Each block contains one row
        builder = DelegatingBlockBuilder()
        item = {"edf":edf,"hypno":events_,"edfPath":path,"ID":str(ids)}
        # item = {"edf": edf,"hypno":events_}
        builder.add(item)
        yield builder.build() 
    
    def load_signal(self,edfSignal_path):
        try:
            return mne.io.read_raw_edf(edfSignal_path,verbose=False)
        except:
            raise ValueError(f"Cannot open signal file: {edfSignal_path}")

    def load_hypno(self,edfHypno_path):
        try:
            hypno = mne.read_annotations(edfHypno_path)
        except:
            raise ValueError(f"Cannot open hypno file: {edfHypno_path}")
        # if len(hypno) == 0:
        return hypno

if __name__ == "__main__":
    # Instantiate the Scorers10 class
    scorers = SleepEDFx()
    kwargs = scorers.kwargs
    # Call the necessary methods or functions
    path_to_dataset = "/data/"
    id_files,signal_files,hypno_files = scorers.get_IDS(path_to_dataset)
    from matplotlib import pyplot as plt
    from ray.data import read_datasource
    ds = read_datasource(
        SleepEDFxRay(signal_files,id_files,hypno_files),
        num_cpus=1,
        concurrency=1)
    
    edf,hypno = scorers.loads(signal_files[0],hypno_files[0])
    print(edf,hypno)
    batch = ds.take(1)


    
    reverse_id = {
        0:"Sleep stage W",
        1:"Sleep stage 1",
        2:"Sleep stage 2",
        3:"Sleep stage 3",
        4:"Sleep stage R",
    }
    event_id = {reverse_id[i]:i for i in set(batch[0]["hypno"][:,2])}
    tmax = 30.0 - 1.0 / edf.info["sfreq"]
    eeg = mne.Epochs(
        raw=batch[0]["edf"].pick_channels(["EEG Fpz-Cz"]),
        events=batch[0]["hypno"],
        event_id=event_id,
        tmin=0.0,
        tmax=tmax,
        baseline=None,
        verbose=False
    )

    # Get epochs and their corresponding labels
    eeg_epochs = eeg.get_data()


    select_ch = "EEG Fpz-Cz"
    import pyedflib
    psg_f = pyedflib.EdfReader(signal_files[0])
    ann_f = pyedflib.EdfReader(hypno_files[0])

    assert psg_f.getStartdatetime() == ann_f.getStartdatetime()
    start_datetime = psg_f.getStartdatetime()

    file_duration = psg_f.getFileDuration()
    epoch_duration = psg_f.datarecord_duration
    if psg_f.datarecord_duration == 60: # Fix problems of SC4362F0-PSG.edf, SC4362FC-Hypnogram.edf
        epoch_duration = epoch_duration / 2
    # Extract signal from the selected channel
    ch_names = psg_f.getSignalLabels()
    ch_samples = psg_f.getNSamples()
    select_ch_idx = -1
    for s in range(psg_f.signals_in_file):
        if ch_names[s] == select_ch:
            select_ch_idx = s
            break
    if select_ch_idx == -1:
        raise Exception("Channel not found.")
    sampling_rate = psg_f.getSampleFrequency(select_ch_idx)
    n_epoch_samples = int(epoch_duration * sampling_rate)
    signals = psg_f.readSignal(select_ch_idx).reshape(-1, n_epoch_samples)

    # Sanity check
    n_epochs = psg_f.datarecords_in_file
    if psg_f.datarecord_duration == 60: # Fix problems of SC4362F0-PSG.edf, SC4362FC-Hypnogram.edf
        n_epochs = n_epochs * 2
    assert len(signals) == n_epochs, f"signal: {signals.shape} != {n_epochs}"

    ann2label = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3, "Sleep stage 4": 3, # Follow AASM Manual
    "Sleep stage R": 4,
    "Sleep stage ?": 6,
    "Movement time": 5
    }
    # Generate labels from onset and duration annotation
    labels = []
    total_duration = 0
    ann_onsets, ann_durations, ann_stages = ann_f.readAnnotations()
    for a in range(len(ann_stages)):
        onset_sec = int(ann_onsets[a])
        duration_sec = int(ann_durations[a])
        ann_str = "".join(ann_stages[a])

        # Sanity check
        assert onset_sec == total_duration

        # Get label value
        label = ann2label[ann_str]

        # Compute # of epoch for this stage
        if duration_sec % epoch_duration != 0:
            raise Exception(f"Something wrong: {duration_sec} {epoch_duration}")
        duration_epoch = int(duration_sec / epoch_duration)

        # Generate sleep stage labels
        label_epoch = np.ones(duration_epoch, dtype=np.int64) * label
        labels.append(label_epoch)

        total_duration += duration_sec


    labels = np.hstack(labels)

    # Label values
    W = 0       # Stage AWAKE
    N1 = 1      # Stage N1
    N2 = 2      # Stage N2
    N3 = 3      # Stage N3
    REM = 4     # Stage REM
    MOVE = 5    # Movement
    UNK = 6     # Unknown
    stage_dict = {
    "W": W,
    "N1": N1,
    "N2": N2,
    "N3": N3,
    "REM": REM,
    "MOVE": MOVE,
    "UNK": UNK,
    }
    # Remove annotations that are longer than the recorded signals
    labels = labels[:len(signals)]

    # Get epochs and their corresponding labels
    x = signals.astype(np.float32)
    y = labels.astype(np.int32)

    # Select only sleep periods
    w_edge_mins = 30
    nw_idx = np.where(y != stage_dict["W"])[0]
    start_idx = nw_idx[0] - (w_edge_mins * 2)
    end_idx = nw_idx[-1] + (w_edge_mins * 2)
    if start_idx < 0: start_idx = 0
    if end_idx >= len(y): end_idx = len(y) - 1
    select_idx = np.arange(start_idx, end_idx+1)
    x = x[select_idx]
    y = y[select_idx]

    # Remove movement and unknown
    move_idx = np.where(y == stage_dict["MOVE"])[0]
    unk_idx = np.where(y == stage_dict["UNK"])[0]
    if len(move_idx) > 0 or len(unk_idx) > 0:
        remove_idx = np.union1d(move_idx, unk_idx)
        select_idx = np.setdiff1d(np.arange(len(x)), remove_idx)
        x = x[select_idx]
        y = y[select_idx]
    print(x.shape, y.shape,hypno.shape)


    
    print("done")