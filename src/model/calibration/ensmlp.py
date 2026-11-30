import sys
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Concatenate, Dropout, BatchNormalization, Add, Reshape
from tensorflow.keras.optimizers import Adam
from pathlib import Path
from src.utils.keras_crps_loss import ClipLayer, zoib_crps_loss


global DEVICE_NAME
DEVICE_NAME = tf.test.gpu_device_name()


# Define class for keras neural network
class EnsMLP():
    def __init__(self,List_num_eeg_features=0, nclasses = 5,calibration=True, pathlog="./", load=False, verbose=False,run_eagerly=False):
        self.pathlog = Path(pathlog)
        self.calibration = calibration
        # self.K = K
        self.List_num_eeg_features = List_num_eeg_features
        self.nclasses = nclasses
        self.run_eagerly = run_eagerly
        
        if self.calibration:
          self.losses = {"probit":'categorical_crossentropy'}
          for i in range(self.nclasses):
            self.losses[f"output_{i}"] = zoib_crps_loss(name=f"zoib_crps_loss_{i}")
        else:
            self.losses = ['categorical_crossentropy']

        if load:
            allmodels = [i for i in os.listdir(self.pathlog) if i.endswith(".keras")]
            allloss = [float(i.split("-")[1].split(".keras")[0]) for i in allmodels]
            bestweight = allmodels[allloss.index(min(allloss))]
            if verbose:
                print(f"Loading model {bestweight}")
            self.model = tf.keras.models.load_model(os.path.join(self.pathlog, bestweight))
        else:
            self.model = self.build_model()


    def build_model(self):
        # input_shape_prob = (self.K,)
        list_inputs_eeg = []
        list_output = []

        # input_prob = Input(shape=input_shape_prob, name='input_prob', dtype=tf.float64)
        # x_prob = Dense(64, activation='relu')(input_prob)
        # x_prob = Dropout(0.3)(x_prob)
        # x = Dense(32, activation='relu')(x_prob)

        enslist = []
        h=0
        for m in range(len(self.List_num_eeg_features)):
            if self.List_num_eeg_features[m][0]!=self.nclasses:
                num_eeg_features = self.List_num_eeg_features[m]
                for i in range(len(num_eeg_features)):
                    list_inputs_eeg.append(Input(shape=(num_eeg_features[i],), name=f'input_{m}_{i}', dtype=tf.float64))
                    x_eeg = Dense(int(num_eeg_features[i] / 2), activation='relu')(list_inputs_eeg[h])
                    x_eeg = Dropout(0.3)(x_eeg)
                    x_eeg = Dense(int(num_eeg_features[i] / 4), activation='relu')(x_eeg)
                    x_eeg = Dropout(0.3)(x_eeg)
                    x_eeg = Dense(32, activation='relu')(x_eeg)
                    x_eeg = Dropout(0.3)(x_eeg)

                    if i==0:
                        x = x_eeg
                    else:
                        x = Concatenate()([x, x_eeg])
                    h+=1
                x = Dense(16, activation='relu')(x)
                x = Dropout(0.3)(x)
                x = Dense(5, activation='softmax')(x)
            else:
                num_eeg_features = self.List_num_eeg_features[m]
                for i in range(len(num_eeg_features)):
                    list_inputs_eeg.append(Input(shape=(num_eeg_features[i],), name=f'input_{m}_{i}', dtype=tf.float64))
                    if i==0:
                        x = list_inputs_eeg[h]
                    else:
                        x = Concatenate()([x, list_inputs_eeg[h]])
                x = Dense(5, activation='softmax')(x)
            enslist.append(x)
            if m==0:
                expectation = x
            else:
                expectation = Concatenate()([expectation, x])
        
        list_output= []
        # expectation = Dense(5, activation='softmax', name="probit")(x)
        if self.calibration:
          for i in range(self.nclasses):
            ssens = Reshape((1,))(enslist[0][:,i])
            for j in range(1,len(self.List_num_eeg_features)):
              tmp = Reshape((1,))(enslist[j][:,i])
              ssens = Concatenate()([ssens, tmp])

            c = Dense(1, activation='sigmoid')(ssens)
            alpha = Dense(1, activation='sigmoid')(ssens)
            a = Dense(1, activation='softplus')(ssens)
            b = Dense(1, activation='softplus')(ssens)
            a = ClipLayer(0.01, 20)(a)
            b = ClipLayer(0.01, 20)(b)
            output = Concatenate(name=f"output_{i}")([c, alpha, a, b])

            # if i ==0:
            #   expectation = tf.keras.ops.round(c)*alpha-a/(a+b)
            # else:
            #   expectation = Concatenate()([expectation, tf.keras.ops.round(c)*alpha-a/(a+b)])

            list_output.append(output)

        outputprobs = Dense(5, activation='softmax', name="probit")(expectation)

        list_output = list_output+[outputprobs]


        assert len(self.losses) == len(list_output)

        # list_inputs = [input_prob] + list_inputs_eeg

        model = Model(inputs=list_inputs_eeg, outputs=list_output)
        model.compile(optimizer=Adam(learning_rate=0.001),
                      loss=self.losses,
                      metrics={"probit":"accuracy"},
                      run_eagerly=self.run_eagerly)
        return model

    def summary(self):
        self.model.summary()

    def fit(self, X, Y, **kwargs):
        self.model.fit(X, Y, **kwargs)

    def predict(self, X, **kwargs):
        return self.model.predict(X, **kwargs)

    def save(self, path):
        self.model.save(path)

    def load(self, path):
        self.model = tf.keras.models.load_model(path)

    def evaluate(self, X, Y, **kwargs):
        return self.model.evaluate(X, Y, **kwargs)