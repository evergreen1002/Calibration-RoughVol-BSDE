# Deep BSDE calibration for rough Bergomi model by Tensorflow

This repository contains a Tensorflow-based implementation for calibrating the rough Bergomi model using the deep BSDE scheme of the paper: [Unsupervised Learning-based Calibration scheme for rough volatility models](https://arxiv.org/abs/2412.02135). 

The framework is designed to calibrate the model parameters, specifically the initial forward variance curve $\xi_0(t)$, the Hurst index $H$, correlation coefficient $\rho$ and volatility of volatility $\eta$, by fitting the market option prices. 





### Key features

- **Deep BSDE solver**: solves the BSDE [1] using neural networks in a forward manner, with market prices as the initial condition.
- **Flexible calibration models**: allows all the model parameters to be time-varying during calibration.
- **Efficient simulation**: implements the mSOE scheme [2] to approximate the fractional kernel and achieves $\mathcal{O}(n)$ cost for the sampling. 





### Prerequisites

The project relies on the following libraries:

- `tensorflow` (>= 2.0)
- `tensorflow-probability`
- `tf-quant-finance`





### Structure

`Constant`: all model parameters are treated as constants during training

`Function_H`: $H$ is parameterized by piecewise constant function while all the remaining parameters are treated as constants.

`Function_xi_H`: ...





### Reference 

1. Bayer, C., Qiu, J., & Yao, Y. (2022). Pricing options under rough volatility with backward SPDEs. *SIAM Journal on Financial Mathematics*, *13*(1), 179-212.
2. Teng, C., & Li, G. (2025). Efficient Calibration in the rough Bergomi model by Wasserstein distance. *arXiv preprint arXiv:2512.00448*.