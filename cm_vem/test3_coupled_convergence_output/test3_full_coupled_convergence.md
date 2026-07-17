# Test 3: fully coupled mVEM-CM-VEM convergence

- Final time: `T = 0.025`
- Time-step rule: `target_dt = 0.2 * h^2`; the actual step is `dt = T / ceil(T / target_dt)`.
- Darcy discretization: k=1 mixed VEM.
- Transport discretization: characteristic method + k=1 conforming VEM.

| cells | h | steps | dt | velocity L2 | order u | pressure L2 | order p | concentration L2 | order c | mass residual | CPU (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.500000e-01 | 2 | 1.250000e-02 | 1.745358e-01 | -- | 1.178456e-01 | -- | 4.675858e-02 | -- | 1.605e-15 | 0.861 |
| 8 | 1.250000e-01 | 8 | 3.125000e-03 | 4.407749e-02 | 1.9854 | 5.895534e-02 | 0.9992 | 1.817599e-02 | 1.3632 | 2.395e-15 | 1.430 |
| 16 | 6.250000e-02 | 32 | 7.812500e-04 | 1.104723e-02 | 1.9964 | 2.946752e-02 | 1.0005 | 5.393854e-03 | 1.7526 | 9.861e-15 | 17.010 |
| 32 | 3.125000e-02 | 128 | 1.953125e-04 | 2.763552e-03 | 1.9991 | 1.473202e-02 | 1.0002 | 1.254465e-03 | 2.1042 | 2.419e-14 | 266.139 |
| 64 | 1.562500e-02 | 512 | 4.882813e-05 | 6.909971e-04 | 1.9998 | 7.365775e-03 | 1.0000 | 1.729855e-04 | 2.8583 | 6.887e-14 | 4706.845 |
