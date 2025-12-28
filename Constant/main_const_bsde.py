import time 
import tensorflow as tf
from solver_constant import * 


class Config(object):
    T = 1                                                                   # terminal time 
    n = 20                                                                  # BSDE discretization grid
    M = 1000                                                                # time steps
    P = 2**14                                                               # number of samples 
    L = 9                                                                   # number of strikes 
    N = 5                                                                   # number of maturities 
    S0 = 3970.15                                                            # initial price of underlying 
    V0 = 0.03775544943713708                                                # initial variance 
    K = [3750, 3800, 3850, 3900, 3950, 4000, 4050, 4100, 4150]              # strikes 
    init_xi = 0.05                                                          # initial guess of \xi_0(t)
    init_H = 0.04                                                           # initial guess of H
    init_rho = -0.6                                                         # initial guess of \rho
    init_eta = 2.5                                                          # initial guess of \eta
    reps = 1e-4                                                             # error tolerance of kernel approximation
    num_hiddens = [32, 32]                                                  # architecture of the feedforward subnet
    num_iterations = 1000                                                   # maximum number of iterations
    valid_size = 2**14                                                      # number of samples generated for BSDE
    datype = tf.float64 
    patience = 5                                                            
    min_delta = 1e-10                                                                        
    


def main(config, seed): 
    bsde_solver = BSDESolver(config, seed)  
    optimizer = bsde_solver.optimizer() 
     
    loss_history = []
    aim_history = []
    param_history = []
    param_history.append([bsde_solver.m_param.xi.numpy(), bsde_solver.m_param.H.numpy(), 
                         bsde_solver.m_param.rho.numpy(), bsde_solver.m_param.eta.numpy()])
    
    wait = 0
    best_aim = float('inf')
    start = time.time()
    for i in range(1, config.num_iterations+1):  
        # Backpropagation
        with tf.GradientTape() as tape:            
            loss, aim_list = bsde_solver.loss_fn()

        # update all the trainable parameters
        params = bsde_solver.trainable_variables       
        grad = tape.gradient(loss, params)
        del tape
        optimizer.apply_gradients(zip(grad, params))
        elapsed_time = time.time() - start

        loss_history.append([loss, elapsed_time])
        xi = bsde_solver.m_param.xi
        H = bsde_solver.m_param.H
        rho = bsde_solver.m_param.rho
        eta = bsde_solver.m_param.eta 
        param_history.append([xi.numpy(), H.numpy(), rho.numpy(), eta.numpy()])
        aim_history.append(aim_list)
        
        np.save(f"FinalResult/const_bsde_loss_history_{seed}.npy", np.array(loss_history))
        np.save(f"FinalResult/const_bsde_aim_history_{seed}.npy", np.array(aim_history))
        np.save(f"FinalResult/const_bsde_param_history_{seed}.npy", np.array(param_history))        
        
        # The early stopping strategy:
        # loss stably converges
        aim = aim_list[0]
        if aim < best_aim - config.min_delta:
            best_aim = aim
            wait = 0
        
        else:
            wait += 1
            if wait >= config.patience:
                print(f'At iteration {i}: aim stably converges at {aim:.2e}')
                break
 

if __name__ == '__main__':
    config = Config()
    seed = [3407, 5821, 7963, 10429, 13513, 17107, 20983, 25111, 29389, 34019]
    
    for s in seed:
        main(config, s)
 

 