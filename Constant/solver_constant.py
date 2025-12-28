import numpy as np
import tensorflow as tf
from tensorflow.keras.constraints import Constraint
import tf_quant_finance as tff
from rBergomiSample import *
from KernalApprox import *


# return the element in a that is nearest to a_val
def find_nearest(a, a_val):   
   idx = np.abs(a - a_val).argmin()
   return a[idx], idx


# constrain the weight within the given bound 
class BoundConstraint(Constraint):    
    def __init__(self, min_val, max_val):
        self.min_val = min_val
        self.max_val = max_val
    
    def __call__(self, w):
        return tf.clip_by_value(w, self.min_val, self.max_val)

def vec(x, num_sample):
    return tf.reshape(x, [num_sample, -1])





# subnet for Z and \tilde{Z}
class FeedForwardSubNet(tf.keras.Model):
    # in_dim: input dimension 
    # out_dim: output_dimension     
    def __init__(self, config, in_dim, out_dim):
        super().__init__()  
        self.in_dim = in_dim
        self.num_hiddens = config.num_hiddens
        self.datype = tf.float64
        
        # total (num_hiddens + 1) bn layers 
        self.bn_layers = [
        tf.keras.layers.BatchNormalization(
            momentum = 0.99,
            epsilon = 1e-6,
            beta_initializer = tf.random_normal_initializer(0, stddev = 0.1),
            gamma_initializer = tf.random_uniform_initializer(0.1, 0.5),
            dtype = self.datype
        )
        for _ in range(len(self.num_hiddens) + 1)
        ]
        
        # total (num_hiddens + 1) dense layers        
        self.dense_layers = [tf.keras.layers.Dense(self.num_hiddens[i], use_bias = True, 
                                                   activation = None, dtype = self.datype) for i in range(len(self.num_hiddens))]
        
        # output = Z or \tilde{Z} 
        self.dense_layers.append(tf.keras.layers.Dense(out_dim, activation = None, dtype = self.datype))


    def call(self, x):        
        # structure: bn -> (dense -> drouput -> bn -> leaky_relu) * len(num_hiddens) -> dense -> drouput -> bn
        x = tf.reshape(x, [-1, self.in_dim])
        x = tf.cast(x, dtype=self.datype) 
        x = self.bn_layers[0](x, training = True)
        for i in range(len(self.num_hiddens)):
            x = self.dense_layers[i](x)
            x = self.bn_layers[i+1](x, training = True)
            x = tf.nn.leaky_relu(x, alpha = 0.3)        
        x = self.dense_layers[-1](x)        
        # x = self.bn_layers[-1](x, training = True)        
        return x



# class of trainable objects: wrapped by keras layer
class model_param(tf.keras.layers.Layer):
    def __init__(self, config):
        super(model_param, self).__init__()
        self.init_xi = tf.keras.initializers.Constant(value = config.init_xi)
        self.init_H = tf.keras.initializers.Constant(value = config.init_H)
        self.init_rho = tf.keras.initializers.Constant(value = config.init_rho)
        self.init_eta = tf.keras.initializers.Constant(value = config.init_eta)
        self.xi = self.add_weight(initializer= self.init_xi, trainable= True, 
                                name='m_xi', dtype = config.datype, constraint=BoundConstraint(0.01, 0.2))
        self.H = self.add_weight(initializer= self.init_H, trainable= True, 
                                name='m_H', dtype = config.datype, constraint=BoundConstraint(0.01, 0.499))
        self.rho = self.add_weight(initializer=self.init_rho, trainable= True, 
                                name='m_rho', dtype = config.datype, constraint=BoundConstraint(-0.999, -0.1))
        self.eta = self.add_weight(initializer=self.init_eta, trainable= True, 
                                name='m_eta', dtype = config.datype, constraint=BoundConstraint(1.0, 4.0))

    def call(self):
        pass


class model(tf.keras.Model):
    def __init__(self, config, seed):
        super(model, self).__init__()
        self.config = config
        self.datype = tf.float64
        self.T = tf.cast(config.T, dtype = self.datype)
        self.N = config.N        
        self.L = config.L  
        S_0 = tf.cast(config.S0, dtype = self.datype)
        self.X0 = tf.math.log(S_0) 
        self.V0 = tf.cast(config.V0, dtype = self.datype)
        self.K = tf.constant(config.K, dtype = self.datype)
        self.m_param = model_param(config)
        self.seed = seed
        self.true_y = tf.constant(np.load(f"../data/train_price.npy"), dtype = self.datype)
        self.n = config.n   
        self.k = int(self.n/self.N)
        self.grid = tf.linspace(0, tf.cast(self.T, tf.int32), self.N+1)[1:] 

        # cubic spline interpolation for interest rate
        r_days = np.load("../data/interest_rate_days.npy")
        r = np.load("../data/interest_rate_zero.npy")
        fine_grid = tf.linspace(0, 1, self.n+1)
        self.spline = tff.math.interpolation.cubic.build_spline(r_days, r)
        # size (n+1, )
        self.r = tf.cast(tff.math.interpolation.cubic.interpolate(fine_grid, self.spline)/100, self.datype)
        cum_r = (self.r[:-1] + self.r[1:]) * self.T/(self.n * 2)
        self.cum_r = tf.math.cumsum(cum_r)

        # time to maturity that nearest to the time grid
        self.T_hist = np.load("../data/near_t_zero.npy")


    def simulation(self, steps, num_samples):
        tf.random.set_seed(self.seed)        
        params = {"X0": self.X0, "V0": self.config.V0 , "xi": self.m_param.xi, "H": self.m_param.H,
                  "rho": self.m_param.rho, "nu": self.m_param.eta}
        
        rbergomi = rBergomi_SOE_tf(steps, self.T, num_samples, params)
        w, w_perp, v, x = rbergomi.generate_paths() 
        return w, w_perp, v, x 
    

    def pricing(self):
        """
        Given calibrated model parameters, compute the option prices by mSOE scheme 
        With time step size 1/1000, MC repetition 2**14
        """
        _, _, _, x = self.simulation(1000, 2**14)
        y_theta = []
        h = 1000/self.N
        for j in range(1, self.N+1):                       
            payoff = tf.reshape(tf.math.exp(x[:, int(j * h -1)] + self.cum_r[j*self.k-1]), [-1, 1]) - tf.reshape(self.K, [1, -1])
            payoff = tf.where(payoff < 0, x = 0, y = payoff)            
            y_theta.append(tf.math.exp(-self.cum_r[j*self.k-1]) * payoff)
        
        y_theta = tf.concat(y_theta, axis = 1)
        # size (dim, )
        y_theta = tf.math.reduce_mean(y_theta, axis = 0)
        return y_theta

    
    
class BSDESolver(model):
    def __init__(self, config, seed):
        super(BSDESolver, self).__init__(config, seed)
        self.tau = self.T/self.n
        self.valid_size = config.valid_size 
        
        Z_net = []
        t_Z_net = []
        for i in range(0, self.n):
            in_dim = i+2            
            out_dim = int((self.N - int(i/self.k)) * self.L)
            Z_net.append(FeedForwardSubNet(config, in_dim, out_dim))
            t_Z_net.append(FeedForwardSubNet(config, in_dim, out_dim))
    
        self.Z_net = Z_net 
        self.t_Z_net = t_Z_net 
    

    
    def call(self):        
        w, w_perp, v, x = self.simulation(self.n, self.valid_size)
        # size (valid_size, n + 1)
        v = tf.concat([tf.ones([self.valid_size, 1], dtype = tf.float64) * self.V0, v], axis = 1)
        x = tf.concat([tf.ones([self.valid_size, 1], dtype = tf.float64) * self.X0, x], axis = 1)  
        
        # terminal: list of y_1, y_2, ..., y_N
        terminal = []        
        for j in range(1, self.N+1):
            indx = int(j * self.k)            
            # size (valid_size, L)
            payoff = tf.reshape(tf.math.exp(x[:, indx] + self.cum_r[indx-1]), [-1, 1]) - tf.reshape(self.K, [1, -1])
            payoff = tf.where(payoff < 0, x = 0, y = payoff)   
            terminal.append(payoff)
        
        # size (N, L)
        y = self.true_y    
        
        # cubic spline interpolation on T, so that y falls on the equidistant grid
        y_interp = tf.TensorArray(tf.float64, size = 0, dynamic_size = True, clear_after_read = False)           
        for i in range(self.L):
            spline = tff.math.interpolation.cubic.build_spline(self.T_hist, y[:, i])
            price_i = tff.math.interpolation.cubic.interpolate(self.grid, spline)
            y_interp = y_interp.write(i, price_i)
        
        # size (N*L, )
        y = tf.reshape(tf.transpose(y_interp.stack()), [-1])        
        loss = 0
        for j in range(1, self.N+1):
            id_end = j * self.k
            id_start = (j-1)* self.k
            for i in range(id_start, id_end):
                # size (valid_size,  i+2)
                input = tf.concat([vec(v[:, :i+1], self.valid_size), vec(x[:, i], self.valid_size)], axis = 1)                
                z = self.Z_net[i].call(input)
                t_z = self.t_Z_net[i].call(input)
                # size (valid_size, (N+1 - j)*L)
                y = (1 + self.r[i] * self.tau) * y + t_z * vec(w[:, i], self.valid_size) + z * vec(w_perp[:, i], self.valid_size)
            loss_j = tf.reduce_mean((terminal[j-1] - y[:, :self.L])**2, axis = 0)
            loss += loss_j
            y = y[:, self.L:]

        # loss
        loss = tf.reduce_mean(loss/ self.N)
        return loss
    

    def loss_fn(self): 
        loss = self.call()       
        y_theta = self.pricing() 
        y_theta = tf.reshape(y_theta, [self.N, self.L])

        # cubic spline interpolation over T
        y_theta_interp = tf.TensorArray(tf.float64, size = 0, dynamic_size = True, clear_after_read = False)           
        for i in range(self.L):
            spline = tff.math.interpolation.cubic.build_spline(self.grid, y_theta[:, i])
            price_i = tff.math.interpolation.cubic.interpolate(self.T_hist, spline)
            y_theta_interp = y_theta_interp.write(i, price_i)
        
        # size (N*L, )
        y_theta_interp = tf.reshape(tf.transpose(y_theta_interp.stack()), [-1]) 
        true_y_ = tf.reshape(self.true_y, [-1])

        aim =  tf.math.reduce_mean((y_theta_interp - true_y_)**2)   
        # rele_err = tf.math.sqrt(tf.reduce_sum((y_theta - self.true_y)**2)/tf.reduce_sum(self.true_y**2))
        rele_err = tf.math.abs(y_theta_interp - true_y_)/true_y_
        avg_rele_err = tf.math.reduce_mean(rele_err)
        max_rele_err = tf.math.reduce_max(rele_err)
        aim_list = [aim, avg_rele_err, max_rele_err]

        return loss, aim_list
    
    def optimizer(self):
        lr_boundaries = [30]
        lr_values = [3e-4, 1e-4] 
        lr_schedule = tf.keras.optimizers.schedules.PiecewiseConstantDecay(lr_boundaries, lr_values)        
        optimizer = tf.keras.optimizers.Adam(learning_rate= lr_schedule, epsilon=1e-8, clipnorm = 1.0) 

        return optimizer
    

class PMCSolver(model):
    def __init__(self, config, seed):
        super(PMCSolver, self).__init__(config, seed)  
    
    def loss_fn(self):
        y_theta = self.pricing() 
        y_theta = tf.reshape(y_theta, [self.N, self.L])

        # cubic spline interpolation over T_hist
        y_theta_interp = tf.TensorArray(tf.float64, size = 0, dynamic_size = True, clear_after_read = False)           
        for i in range(self.L):
            spline = tff.math.interpolation.cubic.build_spline(self.grid, y_theta[:, i])
            price_i = tff.math.interpolation.cubic.interpolate(self.T_hist, spline)
            y_theta_interp = y_theta_interp.write(i, price_i)
        
        # size (N*L, )
        y_theta_interp = tf.reshape(tf.transpose(y_theta_interp.stack()), [-1]) 
        true_y_ = tf.reshape(self.true_y, [-1])

        loss =  tf.math.reduce_mean((y_theta_interp - true_y_)**2)   
        # rele_err = tf.math.sqrt(tf.reduce_sum((y_theta - self.true_y)**2)/tf.reduce_sum(self.true_y**2))
        rele_err = tf.math.abs(y_theta_interp - true_y_)/true_y_
        avg_rele_err = tf.math.reduce_mean(rele_err)
        max_rele_err = tf.math.reduce_max(rele_err)
        aim_list = [loss, avg_rele_err, max_rele_err]

        return loss, aim_list 
    
    def optimizer(self):
        lr_boundaries = [200]
        lr_values = [3e-4, 4e-4] 
        lr_schedule = tf.keras.optimizers.schedules.PiecewiseConstantDecay(lr_boundaries, lr_values)        
        optimizer = tf.keras.optimizers.Adam(learning_rate= lr_schedule, epsilon=1e-8) 
       
        return optimizer