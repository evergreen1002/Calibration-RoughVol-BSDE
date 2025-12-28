import time 
import tensorflow as tf
from solver_xi_eta import * 


class Config(object):
    T = 1
    n = 20    
    M = 1000  # time steps
    P = 2**14   
    L = 9
    N = 5
    S0 = 3970.15
    V0 = 0.03775544943713708    
    K = [3750, 3800, 3850, 3900, 3950, 4000, 4050, 4100, 4150]
    init_xi = 0.05 
    init_H = 0.04
    init_rho = -0.6
    init_eta = 2.5
    reps = 1e-4
    num_pieces = 4
    num_hiddens = [32, 32]
    num_iterations = 1000
    valid_size = 2**14
    datype = tf.float64 
    patience = 5
    min_delta = 1e-10


def main(config, seed): 
    bsde_solver = BSDESolver(config, seed)  
    optimizer = bsde_solver.optimizer() 
     
    loss_history = []
    aim_history = []
    param_history = []
    xi_history = []
    eta_history = []
    param_history.append([bsde_solver.m_param.H.numpy(), bsde_solver.m_param.rho.numpy()])
    xi, eta = bsde_solver.m_param.call(config.n)
    xi_history.append(xi.numpy())
    eta_history.append(eta.numpy())
    
    wait = 0
    best_aim = float('inf')
    start = time.time()
    for i in range(1, config.num_iterations+1):  
        # Backpropagation
        with tf.GradientTape() as tape:            
            loss, aim_list, xi, eta = bsde_solver.loss_fn()

        # update all the trainable parameters
        params = bsde_solver.trainable_variables       
        grad = tape.gradient(loss, params)
        del tape
        optimizer.apply_gradients(zip(grad, params))
        elapsed_time = time.time() - start
        loss_history.append([loss, elapsed_time])        
        H = bsde_solver.m_param.H
        rho = bsde_solver.m_param.rho        
        param_history.append([H.numpy(), rho.numpy()])
        aim_history.append(aim_list)
        xi_history.append(xi)
        eta_history.append(eta)

        
        np.save(f"FinalResult/xi_eta_bsde_loss_history_{seed}.npy", np.array(loss_history))
        np.save(f"FinalResult/xi_eta_bsde_aim_history_{seed}.npy", np.array(aim_history))
        np.save(f"FinalResult/xi_eta_bsde_param_history_{seed}.npy", np.array(param_history))
        np.save(f"FinalResult/xi_eta_bsde_xi_history_{seed}.npy", np.array(xi_history))
        np.save(f"FinalResult/xi_eta_bsde_eta_history_{seed}.npy", np.array(eta_history))
        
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
    # seed = [3407]
    for s in seed:
        main(config, s)
 

 