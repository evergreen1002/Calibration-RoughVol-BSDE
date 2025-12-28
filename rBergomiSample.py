import tensorflow as tf
import tensorflow_probability as tfp
from KernalApprox import *


def Cov_SOE_tf(N, Lambda, tau, H):
    """
    Covariance matrix for mSOE scheme
    :param N: number of summation terms
    :param Lambda: an array contains the nodes with size (N,)
    :param tau: time step size
    :param H: Hurst index
    return: the covariance matrix with size (N+2, N+2)
    """
    Lambda = tf.cast(Lambda, tf.float64)
    tau = tf.cast(tau, tf.float64)
    H = tf.cast(H, tf.float64)

    sqrt_2H = tf.math.sqrt(2 * H)
    H_plus_05 = H + 0.5 

    block_11 = tf.reshape(tau, (1, 1)) 

    block_12 = (1.0 / Lambda) * (1.0 - tf.math.exp(-Lambda * tau))
    block_12 = tf.reshape(block_12, (1, N))   

    block_13 = (sqrt_2H / H_plus_05) * (tau ** H_plus_05)
    block_13 = tf.reshape(block_13, (1, 1))      
    
    Lam_sum = Lambda[:, None] + Lambda[None, :]
    block_22 = (1.0 / Lam_sum) * (1.0 - tf.math.exp(-Lam_sum * tau))  

    term_gamma = tf.math.exp(tf.math.lgamma(H_plus_05))
    term_igamma = tf.math.igamma(H_plus_05, Lambda * tau)
    block_23 = (sqrt_2H / (Lambda ** H_plus_05)) * term_igamma * term_gamma
    block_23 = tf.reshape(block_23, (N, 1))    

    block_33 = tf.reshape(tau ** (2 * H), (1, 1))  

    row1 = tf.concat([block_11, block_12, block_13], axis=1)  
    row_mid = tf.concat([tf.transpose(block_12), block_22, block_23], axis=1)
    row_last = tf.concat([tf.transpose(block_13), tf.transpose(block_23), block_33], axis=1)
    
    cov = tf.concat([row1, row_mid, row_last], axis=0)
    
    return cov
    
    
    

class rBergomi_SOE_tf:
    """
    tensorflow version to solve the rBergomi model by mSOE scheme
    """
    def __init__(self, M, T, P, params):
        #Time discretization
        self.M = M # number of time intervals 
        self.T = T # expiration           
        self.P = P #number of paths to generate 
        self.dtype = tf.float64
        self.tau = tf.cast(self.T / self.M, dtype = self.dtype)
        self.grid = tf.cast(tf.linspace(0, tf.cast(T, tf.int32), self.M + 1), dtype = self.dtype)
        self.X0 = tf.cast(params["X0"], dtype = self.dtype)
        self.V0 = tf.cast(params["V0"], dtype = self.dtype)
        
        #Rough Bergomi model parameters 
        self.xi = params["xi"] # scalar tensor
        self.H = params["H"] # scalar tensor
        self.rho = params["rho"] # scalar tensor
        self.nu = params["nu"] # scalar tensor
        
        # Normal distribution
        self.normal_dist = tfp.distributions.Normal(loc = tf.zeros(1, dtype = self.dtype), scale = tf.ones(1, dtype = self.dtype))

        # Nodes and weights of interpolation  
        soe = quadrature_tf(0.5 - self.H, 1e-4, self.tau, self.T)
        self.Lambda, self.Omega, self.Nexp = soe.main()     

        #Precomputation 
        # size = (1, M)
        self.coef = tf.math.exp(-self.tau * tf.reshape(self.Lambda, [1, -1]))        
        minue = [self.tau **(2 * self.H)]       
        node_mat = self.Lambda[:, tf.newaxis] + self.Lambda[tf.newaxis, :]
        weight_mat = self.Omega[:, tf.newaxis] * self.Omega[tf.newaxis, :]
        coef = 2 * self.H
        for i in range(1, self.M):
            term = weight_mat/node_mat * (tf.exp(-node_mat * self.tau) - tf.exp(-node_mat * self.grid[i+1]))
            minue.append(minue[0] + coef * tf.reduce_sum(term))
        
        self.minue = tf.cast(tf.reshape(tf.stack(minue, axis=0), [1, -1]), self.dtype)
        self.minue = self.nu ** 2/2 * self.minue                 
        
        # compute covariance matrix 
        cov = Cov_SOE_tf(self.Nexp, self.Lambda, self.tau, self.H)

        # decomposition, "root" of covariance matrix
        S,U,V = tf.linalg.svd(cov)
        S_half = tf.math.sqrt(S + 1e-15)
        self.scale = tf.linalg.matmul(tf.linalg.matmul(U, tf.linalg.diag(S_half)), tf.transpose(V))
        

        
    def multi_dist(self):
        normal_sample = tf.squeeze(self.normal_dist.sample(sample_shape = [self.P, self.Nexp + 2]))

        # size (self.P, Nexp + 2)
        return tf.linalg.matmul(normal_sample, self.scale)

    # generate volatility paths without the forward variance curve
    # generate the paths of Brownian motion that drives the stock price 
    def generate_V(self):
        
        W = []
        mul = []
        hist = tf.zeros((self.P, self.Nexp), dtype = self.dtype)
        sample = self.multi_dist()
        W.append(sample[:, 0])
        mul.append(sample[:, -1])
        
        for i in range(2, self.M + 1):    
           
            # size = (self.P, Nexp)
            hist = (hist + sample[:, 1:-1]) * self.coef
            # size = (self.P, )
            hist_part = tf.math.sqrt(2*self.H) * tf.reduce_sum(tf.reshape(self.Omega, [1, -1]) * hist, axis = 1)
            sample = self.multi_dist()
            W.append(sample[:, 0])
            mul.append(sample[:, -1] + hist_part)
       
        W = tf.stack(W, axis = 1)
        mul = tf.stack(mul, axis = 1)
        V = tf.math.exp(self.nu * mul - self.minue) # (self.P, M)
        
        return V, W

    
    def generate_paths(self):
        X = []
        V, W = self.generate_V()
        W_perp = tf.math.sqrt(self.tau) * tf.squeeze(self.normal_dist.sample(sample_shape = [self.P, self.M]))

        # size (P, M)        
        V = self.xi * V
        Z = self.rho * W + tf.math.sqrt(1 - self.rho**2) * W_perp

        # by Forward Euler method，log of stock price        
        X.append((self.X0 - self.V0 * self.tau/2) * tf.ones(self.P, dtype = self.dtype) + tf.math.sqrt(self.V0) * Z[:, 0])

        for j in range(1, self.M):            
            a = X[-1] - V[:, j-1] * self.tau/2 + tf.math.sqrt(V[:, j-1]) * Z[:, j]
            X.append(a)
        X = tf.stack(X, axis = 1)

        return W, W_perp, V, X