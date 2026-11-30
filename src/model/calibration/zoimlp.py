import sys
import os
script_path = os.path.dirname(os.path.abspath(__file__))
if script_path not in sys.path:
    sys.path.insert(0, script_path)
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Concatenate, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam

from src.utils.keras_crps_loss import ClipLayer, zoib_crps_loss
from pathlib import Path

global DEVICE_NAME
DEVICE_NAME = tf.test.gpu_device_name()

# Define class for keras neural network
class NNCbinf():
    def __init__(self, K=0, List_num_eeg_features=0,typefusion=None,pathlog="./",load=False,verbose=False):
        self.pathlog = Path(pathlog)

        self.typefusion = typefusion
        self.K = K
        self.List_num_eeg_features = List_num_eeg_features
        if load:
            allmodels = [i for i in os.listdir(self.pathlog) if i.endswith(".keras")]
            allloss = [float(i.split("-")[1].split(".keras")[0]) for i in allmodels]
            # allloss = [int(i.split(".")[1].split("-")[0]) for i in allmodels]
            bestweight = allmodels[allloss.index(min(allloss))]
            if verbose:
                print(f"Loading model {bestweight}")
            self.model = tf.keras.models.load_model(os.path.join(self.pathlog,bestweight),custom_objects={'method': zoib_crps_loss, 'ClipLayer': ClipLayer})

            # self.model = tf.keras.models.load_model(os.path.join(self.pathlog,bestweight),custom_objects={'zoib_crps_loss': self.zoib_crps_loss})
        else:
            self.model = self.build_model()
        

    def build_model(self):
        # Define the input shapes
        input_shape_prob = (self.K,)  # K ensemble of sleep staging probabilities


        list_inputs_eeg = []
        if self.typefusion=="Earlyfusion":
            input_prob = Input(shape=input_shape_prob, name='input_prob', dtype=tf.float64)
            N = 0
            for i in range(len(self.List_num_eeg_features)):
                input_eeg = Input(shape=(self.List_num_eeg_features[i],), name=f'input_eeg_{i}', dtype=tf.float64)
                list_inputs_eeg.append(input_eeg)
                N += self.List_num_eeg_features[i]
            x = Concatenate()([input_prob]+list_inputs_eeg)
            # Define the dense layers for EEG features
            x = Dense(int(N/4), activation='relu')(x)
            x = Dropout(0.3)(x)
            x = Dense(int(N/8), activation='relu')(x)
            x = Dropout(0.3)(x)
            x = Dense(int(N/16), activation='relu')(x)
            x = Dropout(0.3)(x)
            x = Dense(int(N/32), activation='relu')(x)

            x = Dropout(0.3)(x)
            x = Dense(32, activation='relu')(x)

        elif self.typefusion=="Latefusion":
            input_prob = Input(shape=input_shape_prob, name='input_prob', dtype=tf.float64)

            # Define the dense layers for EEG features
            x_prob = Dense(64, activation='relu')(input_prob)
            x_prob = Dropout(0.3)(x_prob)
            x = Dense(32, activation='relu')(x_prob)
            for i in range(len(self.List_num_eeg_features)):
                list_inputs_eeg.append(Input(shape=(self.List_num_eeg_features[i],), name=f'input_eeg_{i}', dtype=tf.float64))
                x_eeg = Dense(int(self.List_num_eeg_features[i]/2), activation=f'relu')(list_inputs_eeg[i])
                x_eeg = Dropout(0.3)(x_eeg)
                x_eeg = Dense(int(self.List_num_eeg_features[i]/4), activation=f'relu')(x_eeg)
                x_eeg = Dropout(0.3)(x_eeg)
                x_eeg = Dense(32, activation=f'relu')(x_eeg)
                x = Concatenate()([x,x_eeg])
            # Concatenate the outputs of the two branches
        else:
            input_prob = Input(shape=input_shape_prob, name='input_prob', dtype=tf.float64)
            x_prob = Dense(64, activation='relu')(input_prob)
            x_prob = Dropout(0.3)(x_prob)
            x = Dense(32, activation='relu')(x_prob)


        # Add more dense layers after concatenation
        x = Dropout(0.3)(x)
        x = Dense(16, activation='relu')(x)
        # Output layers for the parameters of the CRPS loss function
        output_c = Dense(1, activation='sigmoid', name='output_c')(x)
        output_alpha = Dense(1, activation='sigmoid', name='output_alpha')(x)
        output_a = Dense(1, activation='softplus', name='output_a')(x)
        output_b = Dense(1, activation='softplus', name='output_b')(x)
          # Ensure output_c is 0 or 1
        output_a = ClipLayer(0.01, 20)(output_a) # Ensure output_a is positive
        output_b = ClipLayer(0.01, 20)(output_b) # Ensure output_b is positive


        # output_a = tf.clip_by_value(output_a, 0.01, 30)
        # output_b = tf.clip_by_value(output_b, 0.01, 30)

        output = Concatenate()([output_c, output_alpha, output_a, output_b])
        
        list_inputs = [input_prob]+list_inputs_eeg

        model = Model(inputs=list_inputs, outputs=[output])

        
        # Compile the model with the custom CRPS loss
        model.compile(optimizer=Adam(learning_rate=0.001), loss=self.zoib_crps_loss)
                      # run_eagerly=True)

        return model
    
    def summary(self):
        self.model.summary()

    def fit(self,X,Y,**kwargs):
        self.model.fit(X,Y,**kwargs)


    def predict(self,X,**kwargs):
        return self.model.predict(X,**kwargs)

    def save(self,path):
        self.model.save(path)

    def load(self,path):
        self.model = tf.keras.models.load_model(path)

    def evaluate(self,X,Y,**kwargs):
        return self.model.evaluate(X,Y,**kwargs)





