import tensorflow as tf
import tensorflow_probability as tfp
from KernalApprox import *



def Cov_SOE_tf(tau, Lambda, H, dtype):
    """
    Covariance matrix for mSOE scheme at time step t_i for i = 1, ..., M-1
    :param tau: time step size
    :param Lambda: nodes of interpolation
    :param H: Hurst index
    return: the covariance matrix with size (N+2, N+2)
    """
    Lambda = tf.cast(Lambda, dtype)
    tau = tf.cast(tau, dtype)
    H = tf.cast(H, dtype)
    
    N = tf.shape(Lambda)[0]    
    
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


def Cov_tf(tau, H, dtype): 
    """
    Covariance matrix for mSOE scheme at time step t_M
    :param tau: time step size    
    :param H: Hurst index
    return: the covariance matrix with size (2, 2)
    """
    tau = tf.cast(tau, dtype)
    H = tf.cast(H, dtype)
    
    c11 = tau
    c12 = tf.math.sqrt(2 * H) * (tau**(H + 0.5)) / (H + 0.5)
    c22 = tau**(2 * H)
    
    row1 = tf.stack([c11, c12])
    row2 = tf.stack([c12, c22])
    return tf.stack([row1, row2])
    



class rBergomi_SOE_tf:
    """
    tensorflow version to solve the rBergomi model with time-dependent model parameters by mSOE scheme
    """
    def __init__(self, M, T, P, params):
        #Time discretization
        self.M = M # number of time intervals 
        self.T = T # expiration           
        self.P = P #number of paths to generate
        self.dtype = tf.float64
        self.tau = tf.cast(self.T / self.M, dtype = self.dtype)
        self.grid = tf.cast(tf.linspace(0, tf.cast(self.T, tf.int32), self.M + 1), dtype = self.dtype)
        self.X0 = tf.cast(params["X0"], dtype = self.dtype)
        self.V0 = tf.cast(params["V0"], dtype = self.dtype)

        #Rough Bergomi model parameters
        self.xi = params["xi"] # could be either tensor or scalar
        self.H = params["H"] # tensor of size (1, M)
        self.rho = params["rho"] # could be either tensor or scalar
        self.nu = params["nu"] # could be either tensor or scalar

        # Normal distribution
        self.normal_dist = tfp.distributions.Normal(loc = tf.zeros(1, dtype = self.dtype), scale = tf.ones(1, dtype = self.dtype)) 
        

        # Nodes and weights of interpolation        
        Lambda_ = []
        Omega_ = []

        soe = quadrature_tf(0.5 - self.H[0, 0], 1e-4, self.tau, self.T)
        lambda_i, omega_i, _ = soe.main()
        Lambda_.append(lambda_i)
        Omega_.append(omega_i)

        for i in range(1, self.M):   
            if tf.math.abs(self.H[0, i] - self.H[0, i-1]) > 1e-8:
                soe = quadrature_tf(0.5 - self.H[0, i], 1e-4, self.tau, self.T)
                lambda_i, omega_i, _ = soe.main()                    
                
            Lambda_.append(lambda_i)
            Omega_.append(omega_i)

        # size = (M, Nexp)        
        self.Lambda = tf.stack(Lambda_)
        self.Omega = tf.stack(Omega_)
        self.Nexp = self.Lambda.shape[1]

        # Compute \calV(t_i)^j for i = 2,...,M; j = 1,..., Nexp        
        calV = []
        calV.append(tf.ones([self.Nexp], self.dtype))
        

        for i in range(1, self.M-1):
            lam_1 = self.Lambda[i, :]
            lam_2 = self.Lambda[i+1, :]
            t = self.grid[i+1]
            row_i = tf.math.sqrt(lam_1/lam_2 * (tf.math.exp(-2 * lam_2 * t) - tf.math.exp(-2 * lam_2 * self.tau))/\
                                (tf.math.exp(-2 * lam_1 * t) - tf.math.exp(-2 * lam_1 * self.tau)))
            
            calV.append(row_i)
        # size = (M-1, Nexp)
        self.calV = tf.stack(calV)

        # Precomputation        
        # size = (1, M)
        # self.minue = self.nu**2/2 * tf.reshape(self.grid[1:], [1, -1])**(2 * self.H)
        minue = [self.tau ** (2 * self.H[0, 0])]        

        for i in range(1, M):
            node_mat = self.Lambda[i, :][:, tf.newaxis] + self.Lambda[i, :][tf.newaxis, :]
            weight_mat = self.Omega[i, :][:, tf.newaxis] * self.Omega[i, :][tf.newaxis, :]

            term_1 = self.tau ** (2*self.H[0, i])
            term_2 = weight_mat / node_mat * (tf.exp(-node_mat * self.tau) - tf.exp(-node_mat * self.tau * (i+1)))
            term_2 = 2 * self.H[0, i] * tf.reduce_sum(term_2)
            minue.append(term_1 + term_2)
        
        self.minue = tf.cast(tf.reshape(tf.stack(minue, axis = 0) * self.nu**2/2, [1, -1]), dtype = self.dtype)

        
    def multi_dist(self, i):
        """
        i: time step t_{i+1}
        i = 0, ..., M-1
        """
        # compute covariance matrix 
        if i == self.M-1:            
            cov = Cov_tf(self.tau, self.H[0, i], self.dtype)            
        else: 
            cov = Cov_SOE_tf(self.tau, self.Lambda[i+1, :], self.H[0, i], self.dtype)                    
        
        # decomposition, "root" of covariance matrix
        S,U,V = tf.linalg.svd(cov)
        S_half = tf.math.sqrt(S + 1e-15)
        scale = tf.linalg.matmul(tf.linalg.matmul(U, tf.linalg.diag(S_half)), tf.transpose(V))         
        normal_sample = tf.squeeze(self.normal_dist.sample(sample_shape = [self.P, cov.shape[0]]))

        # size = (self.P, 2) or (P, Nexp + 2)
        return tf.linalg.matmul(normal_sample, scale)

    
    def generate_V(self):   
        """
        Generate volatility paths without multiplying the forward variance curve
        Generate the paths of Brownian motion that drives the stock price 
        """     
        W = []
        mul = []
        hist = tf.zeros((self.P, self.Nexp), dtype = self.dtype)
        sample = self.multi_dist(0)
        W.append(sample[:, 0])
        mul.append(sample[:, -1])
        
        for i in range(self.M - 1):
            # size = (1, Nexp)
            coef = tf.math.exp(-self.tau * tf.reshape(self.Lambda[i+1, :], [1, -1]))
            # size = (P, Nexp)
            hist = (hist * self.calV[i, :]+ sample[:, 1:-1]) * coef
            # size = (P, )
            hist_part = tf.math.sqrt(2*self.H[0, i+1]) * tf.reduce_sum(tf.reshape(self.Omega[i+1], [1, -1]) * hist, axis = 1)
            sample = self.multi_dist(i+1)
            W.append(sample[:, 0])
            mul.append(sample[:, -1] + hist_part)
        
        # size = (P, M)       
        W = tf.stack(W, axis = 1)
        mul = tf.stack(mul, axis = 1)
        V = tf.math.exp(self.nu * mul - self.minue) 
        
        return V, W

    
    def generate_paths(self):
        """
        Generate paths of log stock price
        """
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
    

