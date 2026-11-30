import sys
import os
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
from src.model.calibration.zoimlp import NNCbinf
from src.model.calibration.ensmlp import EnsMLP
from sklearn.preprocessing import MinMaxScaler
import json
import tensorflow as tf

def main(args):
    # open config file
    with open(args.config_path) as f:
        config = json.load(f)

    path_data = args.path_data
    path_save = args.path_save

    configload = config.get("configload",{})
    configtraining = config.get("configtraining",{})
    configprepro = config.get("configprepro",{})
    earlystoppingpatience = config.get("earlystoppingpatience",10)
    typefusion = config.get("typefusion",None)
    typemodel = config.get("typemodel","EnsMLP")
    calibration = config.get("calibration",1)

    import imp
    module = imp.load_source("preprocess", args.preproscript_path)
    #Then call the function

    X,y = module.load(path_data,**configload)

    # check if method preprocess is present in the module
    if hasattr(module, 'preprocess'):
        X,y = module.preprocess(X,y,**configprepro)

    
    my_callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=earlystoppingpatience),
        tf.keras.callbacks.ModelCheckpoint(filepath=os.path.join(path_save,f'{args.nameModel}'+'.{epoch:02d}-{val_loss:.2f}.keras')),
        tf.keras.callbacks.TensorBoard(log_dir=path_save),
    ]



    if typemodel == "EnsMLP":

        os.makedirs(path_save,exist_ok=True)
        if calibration:
            my_callbacks = [
                tf.keras.callbacks.EarlyStopping(patience=earlystoppingpatience),
                tf.keras.callbacks.ModelCheckpoint(filepath=os.path.join(path_save,'model.{epoch:02d}-{val_loss:.4f}-{val_probit_accuracy:.4f}.keras')),
                tf.keras.callbacks.TensorBoard(log_dir=path_save),]
        else:
            my_callbacks = [
                tf.keras.callbacks.EarlyStopping(patience=earlystoppingpatience),
                tf.keras.callbacks.ModelCheckpoint(filepath=os.path.join(path_save,'model.{epoch:02d}-{val_loss:.4f}-{val_accuracy:.4f}.keras')),
                tf.keras.callbacks.TensorBoard(log_dir=path_save),]

        import pickle
        scaler = []
        List_num_eeg_features = []
        Xprepro = []
        for i in range(len(X)):
            List_num_eeg_features_tmp = []
            for j in range(len(X[i])):
                scaler_tmp = MinMaxScaler()
                Xprepro.append(scaler_tmp.fit_transform(X[i][j]))

                List_num_eeg_features_tmp.append(X[i][j].shape[1])
                scaler.append(scaler_tmp)
            List_num_eeg_features.append(List_num_eeg_features_tmp)
        with open(os.path.join(path_save,"scaler.pkl"),"wb") as f:
            pickle.dump(scaler,f)
        # model = MLPclass(K=Xtrain[0].shape[1],List_num_eeg_features=List_num_eeg_features,pathlog = path_save_tmp,typefusion=typefusion)
        tf.keras.backend.clear_session()
        model = EnsMLP(List_num_eeg_features=List_num_eeg_features,pathlog = path_save,calibration=calibration,run_eagerly=False)


        configtraining["verbose"]=False
        if calibration:
            yshape = y.shape[1]
            loss_dict = {"probit":y}+{f"output_{i}":y[:,i] for i in range(yshape)}
            model.fit(Xprepro,loss_dict,callbacks=my_callbacks,**configtraining)
        else:
            model.fit(Xprepro,y,callbacks=my_callbacks,**configtraining)

        if typefusion == "Latefusion":
            import pickle
            scaler = MinMaxScaler()
            X[1] = scaler.fit_transform(X[1])

            with open(os.path.join(path_save,"scaler.pkl"),"wb") as f:
                pickle.dump(scaler,f)


            model = NNCbinf(K=X[0].shape[1],num_eeg_features=X[1].shape[1],pathlog = path_save)

        elif typefusion == "Earlyfusion":
            import pickle
            scaler = MinMaxScaler()
            X[1] = scaler.fit_transform(X[1])
            with open(os.path.join(path_save,"scaler.pkl"),"wb") as f:
                pickle.dump(scaler,f)
            model = NNCbinf(K=0,num_eeg_features=X[0].shape[1],pathlog = path_save)
        elif typefusion is None:
            model = NNCbinf(K=X[0].shape[1],num_eeg_features=0,pathlog = path_save, scaler = None)
    
    model.summary()
    model.fit(X,y,callbacks=my_callbacks,**configtraining)
        
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Train the model')
    parser.add_argument('--nameModel', type=str, help='Name of the model')
    parser.add_argument('--path_data', type=str, help='Path to the data')
    parser.add_argument('--path_save', type=str, help='Path to save the model')
    parser.add_argument('--config_path', type=str, help='Path to the config file')
    parser.add_argument('--preproscript_path', type=str, help='Path to the preprocess script')
    args = parser.parse_args()
    main(args)