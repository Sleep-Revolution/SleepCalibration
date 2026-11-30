from scipy.stats import beta
import scipy.integrate as integrate
from scipy import special
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

# Define the probability density function of the zero or one inflated beta distribution
def bic(x,c,alpha,a,b):
    if c==x:
        return alpha
    else:
        if x>=1:
            x=0.99
        if x<=0:
            x=0.01
        return (1-alpha)*beta.pdf(x, a, b)

# Define the cumulative distribution function of the zero or one inflated beta distribution
def BIc( x,c,alpha,a,b):
    if x>=1:
        x=0.99
    if x<=0:
        x=0.01
    return (1 - alpha) * beta.cdf(x, a, b) + alpha *((x >= c) &(x <= 1))

# Define the quantile function of the zero or one inflated beta distribution
def BIcq(p,c,alpha,a,b):
    if p <= alpha:
        return c
    else:
        return beta.rvs(a, b)
    
def rvs(c,alpha,a,b, size=1,seed=0):
    np.random.seed(seed)
    p = np.random.rand(size)
    return np.array([BIcq(pp,c,alpha,a,b) for pp in p])

def crps_operation(y,c,alpha,a,b,intg=False):
    if intg:
        return integrate.quad(lambda x: (BIc(x,c,alpha,a,b)-1)**2 if x>=y else (BIc(x,c,alpha,a,b))**2, 0, 1)[0]
    else:
        if y>=1:
            y=0.9999
        if y<=0:
            y=0.0001
        if c==0:
            part1 = y*(2*BIc(y,c,alpha,a,b)-1)
            part21= a/(a+b)*(1-2*beta.cdf(y,a+1,b)-alpha)
            part22=-(1-alpha)*(2*special.beta(2*a+1,2*b)/(a*special.beta(a,b)**2))
            part2 = (1-alpha)*(part21+part22)
        if c==1:
            part1 = y*(2*(1-alpha)*beta.cdf(y,a,b)-1)+alpha**2
            part21= a/(a+b)*(1-2*beta.cdf(y,a+1,b)+alpha)
            part22=-(1-alpha)*(2*special.beta(2*a+1,2*b)/(a*special.beta(a,b)**2))
            part2 = (1-alpha)*(part21+part22)
        return part1+part2

def crps(y,c,alpha,a,b,intg=False):
    if isinstance(y, (int, float)):
        return crps_operation(y,c,alpha,a,b,intg)
    else:
        crpsv = np.vectorize(crps_operation,excluded=["c","alpha","a","b","intg"])
        return crpsv(y=y,c=c,alpha=alpha,a=a,b=b,intg=intg)


def compute_c_alpha_a_b(row):
    if sum((row==0)|(row==1))>0:
        c = int(np.mean(row[(row==0)|(row==1)]).round(0))
    else:
        c = int(np.mean(row).round(0)>0.5)
    alpha = np.mean((row==c))
    mu = np.mean(row[row!=c])

    
    if sum(row!=c)>1:
        s2 = np.var(row[row!=c])
        a = mu*(mu*(1-mu)/s2-1)
        b = a*(1-mu)/mu
    else:
        a = 0
        b = 0
    return c,alpha,a,b



# Define the crps_operation function
def crps_tf(y, c, alpha, a, b):
    #check if c is a tf.float
    # if isinstance(c,tf.Tensor):
    c = tf.cast(tf.round(c), y.dtype)

    try:
        y = tf.clip_by_value(y, 0.0001, 0.9999)
        beta_dist = tfp.distributions.Beta(a+1, b)

        params_2a12b = tf.concat([2*tf.reshape(a, (a.shape[0], 1)) + 1, 2*tf.reshape(b, (b.shape[0], 1))], axis=-1)
        params_ab = tf.concat([tf.reshape(a,(a.shape[0],1)),tf.reshape(b,(b.shape[0],1))],axis=-1)

        part221 = (2 * tf.math.exp(tf.math.lbeta(params_2a12b)))
        part222 = (a * tf.math.exp(tf.math.lbeta(params_ab))**2)
        
        part22 = -(1 - alpha) * (part221 / part222)
        # create an empty tensorf of size y:
        part1 = tf.zeros_like(y)
        part21 = tf.zeros_like(y)

        # create a mask with c == 0
        mask_c0 = tf.cast(tf.equal(c, 0), dtype=tf.bool)

        # create a mask with c == 1
        mask_c1 = tf.cast(tf.equal(c, 1), dtype=tf.bool)

        part10 = y * (2 * BIc_tf(y, c, alpha, a, b) - 1)
        part11 = y * (2 * (1 - alpha) * tfp.distributions.Beta(a, b).cdf(y) - 1) + alpha ** 2

        # use the mask to calculate the part1 and part21
        part1 = tf.where(mask_c0, part10, part1)
        part1 = tf.where(mask_c1, part11, part1)

        part210 =  a / (a + b) * (1 - 2 * beta_dist.cdf(y) - alpha)
        part211 =  a / (a + b) * (1 - 2 * beta_dist.cdf(y) + alpha)
        part21 = tf.where(mask_c0, part210, part21)
        part21 = tf.where(mask_c1, part211, part21)
        # if c == 0:
        #     part1 = y * (2 * BIc_tf(y, c, alpha, a, b) - 1)
        #     part21 = a / (a + b) * (1 - 2 * beta_dist.cdf(y) - alpha)
        # elif c == 1:
        #     part1 = y * (2 * (1 - alpha) * tfp.distributions.Beta(a, b).cdf(y) - 1) + alpha ** 2
        #     part21 = a / (a + b) * (1 - 2 * beta_dist.cdf(y) + alpha)
        # print(part21,part22)
        part2 = (1 - alpha) * (part21 + part22)
    except Exception as e:
        print(y,c,alpha,a,b)
        raise e
    return part1 + part2

# Define the BIc function
def BIc_tf(x, c, alpha, a, b):
    x = tf.clip_by_value(x, 0.0001, 0.9999)
    # print(alpha * tf.cast(tf.logical_and(x >= c, x <= 1), dtype=x.dtypes))
    return (1 - alpha) * tfp.distributions.Beta(a, b).cdf(x) + alpha * tf.cast(tf.logical_and(x >= c, x <= 1),x.dtype)


if __name__ == "__main__":
    # Test the crps_operation function

    # a = tf.constant([0.5])
    # b = tf.constant([0.5])

    # print(tf.concat([a,b],axis=0).shape,tf.math.lbeta(tf.concat([a,b],axis=0)))

    # a = tf.constant([[0.5,0.5]])
    # b = tf.constant([[0.5,0.5]])
    # print(tf.concat([a,b],axis=0).shape,tf.math.lbeta(tf.concat([a,b],axis=0)))

    # # create a tests case with tensor of size 240
    y = tf.constant([0.9365769,0.7133601])
    c = tf.constant([0.0,1.0])
    alpha = tf.constant([0.42089283,0.1])
    a = tf.constant([0.5080031,1])
    b = tf.constant([0.6142967,2])
    # params_2a12b = tf.concat([2*tf.reshape(a,(a.shape[0],1))+1,2*tf.reshape(b,(b.shape[0],1))],axis=-1)
    # params_ab = tf.concat([tf.reshape(a,(a.shape[0],1)),tf.reshape(b,(b.shape[0],1))],axis=-1)


    # tf.Tensor([0.7133601], shape=(1,), dtype=float32) tf.Tensor(nan, shape=(), dtype=float32) tf.Tensor(nan, shape=(), dtype=float32) tf.Tensor(nan, shape=(), dtype=float32) tf.Tensor(nan, shape=(), dtype=float32)
    # tf.Tensor([0.9365769], shape=(1,), dtype=float32) tf.Tensor(0.0, shape=(), dtype=float32) tf.Tensor(0.42089283, shape=(), dtype=float32) tf.Tensor(0.5080031, shape=(), dtype=float32) tf.Tensor(0.6142967, shape=(), dtype=float32)
    
    
    # y = tf.constant([0.9365769])
    # c = tf.constant([0.0])
    # alpha = tf.constant([0.42089283])
    # a = tf.constant([0.5080031])
    # b = tf.constant([0.6142967])
    
    crps_value = crps_tf(y, c, alpha, a, b)
    # print(tf.reduce_mean(crps_value))
    print("CRPS value:", crps_value.numpy(),crps(0.9365769,0,0.42089283,0.5080031,0.6142967),crps(0.7133601,1,0.1,1,2))
