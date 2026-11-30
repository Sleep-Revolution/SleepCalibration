import tensorflow_probability as tfp
import numpy as np
import tensorflow as tf

global DEVICE_NAME
DEVICE_NAME = tf.test.gpu_device_name()

class ClipLayer(tf.keras.Layer):
    def __init__(self, minvalue=0.01, maxvalue=20, **kwargs):
        super(ClipLayer, self).__init__(**kwargs)
        self.minvalue = minvalue
        self.maxvalue = maxvalue
    def call(self, x):
        return tf.clip_by_value(x, self.minvalue, self.maxvalue)
    
    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'minvalue': self.minvalue,
            'maxvalue': self.maxvalue
        })
        return config

    @classmethod
    def from_config(cls,config):
        return cls(**config)

# @tf.keras.utils.register_keras_serializable(name='method')
class zoib_crps_loss(tf.keras.losses.Loss):
    def __init__(self, name="zoib_crps_loss_0",run_eagerly=False, method=None,**kwargs):
        super(zoib_crps_loss,self).__init__(name=name, **kwargs)
        self.run_eagerly = run_eagerly

    def call(self, y_true, y_pred):
        return self.zoib_crps_loss(y_true, y_pred)

    def zoib_crps_loss(self, y_true, y_pred):
        y = tf.keras.ops.reshape(y_true, [-1])
        c = y_pred[:, 0]
        alpha = y_pred[:, 1]
        a = y_pred[:, 2]
        b = y_pred[:, 3]
        crps_loss = 0
        if tf.test.gpu_device_name() == '/device:GPU:0':
            try:
                alpha = tf.keras.ops.clip(alpha, 0.001, 0.9999)
                c = tf.keras.ops.round(c)
                y = tf.keras.ops.clip(y, 0.001, 0.9999)
                beta_dist = tfp.distributions.Beta(a + 1, b)
                params_2a12b = tf.concat([tf.expand_dims(2 * a + 1, axis=-1), tf.expand_dims(2 * b, axis=-1)], axis=-1)
                params_ab = tf.concat([tf.expand_dims(a, axis=-1), tf.expand_dims(b, axis=-1)], axis=-1)
                params_2a12b = tf.keras.ops.map(lambda x: tf.math.lbeta([x[0], x[1]]), params_2a12b)
                params_ab = tf.keras.ops.map(lambda x: tf.math.lbeta([x[0], x[1]]), params_ab)
                part221 = (2 * tf.exp(params_2a12b))
                part222 = (a * tf.exp(params_ab) ** 2)
                part22 = -(1 - alpha) * (part221 / part222)
                part1 = tf.zeros_like(y)
                part21 = tf.zeros_like(y)
                mask_c0 = tf.equal(c, 0)
                mask_c1 = tf.equal(c, 1)
                part10 = y * (2 * self.BIc_ops(y, c, alpha, a, b) - 1)
                part11 = y * (2 * (1 - alpha) * tfp.distributions.Beta(a, b).cdf(y) - 1) + alpha ** 2
                part1 = tf.where(mask_c0, part10, part1)
                part1 = tf.where(mask_c1, part11, part1)
                part210 = a / (a + b) * (1 - 2 * beta_dist.cdf(y) - alpha)
                part211 = a / (a + b) * (1 - 2 * beta_dist.cdf(y) + alpha)
                part21 = tf.where(mask_c0, part210, part21)
                part21 = tf.where(mask_c1, part211, part21)
                part2 = (1 - alpha) * (part21 + part22)
                crps_loss = part1 + part2
            except Exception as e:
                print(y, c, alpha, a, b, crps_loss, tf.reduce_mean(crps_loss))
                raise e

            crps_loss = tf.reduce_mean(crps_loss)
            if self.run_eagerly:
              assert crps_loss>=0, f"y={y}, c={c}, alpha={alpha}, a={a}, b={b}, crps_loss={crps_loss}"
              assert np.isnan(crps_loss)==False, "y={y}, c={c}, alpha={alpha}, a={a}, b={b}, crps_loss={crps_loss}"
            return crps_loss
        else:
            c = tf.round(c)
            alpha = tf.clip_by_value(alpha, 0.001, 0.9999)
            y = tf.clip_by_value(y, 0.001, 0.9999)
        return tf.reduce_mean(crps_loss)

    def get_config(self):
        base_config = super().get_config()
        config = {
           "name": self.name,
            "method": tf.keras.utils.register_keras_serializable(),
            "run_eagerly": self.run_eagerly

        }
        return {**base_config, **config}

    # @classmethod
    # def from_config(cls, config):
    #     sublayer_config = config.pop("sublayer")
    #     sublayer = keras.saving.deserialize_keras_object(sublayer_config)
    #     return cls(sublayer, **config)


    def BIc_ops(self, x, c, alpha, a, b):
        x = tf.keras.ops.clip(x, 0.0001, 0.9999)
        return (1 - alpha) * tfp.distributions.Beta(a, b).cdf(x) + alpha * tf.cast(tf.logical_and(x >= c, x <= 1), x.dtype)
