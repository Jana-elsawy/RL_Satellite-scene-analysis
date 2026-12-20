# Evaluation on the held-out test blocks

Input: baked-in study area (sample_data is empty). Seed 0. 5 windows, 186 test tiles. Reference labels are ESA WorldCover 2021 built-up (a satellite-derived product, not hand-drawn).

Timing: coarse U-Net 4.4s over the scene; fine U-Net 24 ms per tile (full scan of the test tiles: 4s).

## Merged-map F1

```
policy                 10%        25%        50%    (merged-map f1, mean ± std over seeds)
coarse only          0.781                      
random           0.784±0.001  0.791±0.001  0.802±0.001
ndbi_rank            0.783       0.787       0.800 
ndvi_low_rank        0.782       0.787       0.799 
uncertainty          0.785       0.793       0.807 
ridge_ranker         0.786       0.792       0.805 
onestep_reinforce 0.786±0.001  0.793±0.002  0.804±0.002
dqn              0.786±0.001  0.793±0.002  0.801±0.002
oracle               0.795       0.805       0.809 
full scan            0.819                      
```

## Merged-map IOU

```
policy                 10%        25%        50%    (merged-map iou, mean ± std over seeds)
coarse only          0.641                      
random           0.645±0.001  0.655±0.002  0.670±0.002
ndbi_rank            0.643       0.649       0.667 
ndvi_low_rank        0.642       0.649       0.666 
uncertainty          0.646       0.657       0.677 
ridge_ranker         0.647       0.655       0.674 
onestep_reinforce 0.647±0.001  0.657±0.003  0.672±0.003
dqn              0.648±0.002  0.657±0.002  0.668±0.003
oracle               0.660       0.673       0.679 
full scan            0.694                      
```

## Merged-map RECALL

```
policy                 10%        25%        50%    (merged-map recall, mean ± std over seeds)
coarse only          0.761                      
random           0.770±0.002  0.787±0.004  0.813±0.004
ndbi_rank            0.769       0.776       0.803 
ndvi_low_rank        0.764       0.776       0.799 
uncertainty          0.775       0.789       0.827 
ridge_ranker         0.776       0.793       0.825 
onestep_reinforce 0.771±0.003  0.788±0.005  0.814±0.007
dqn              0.773±0.002  0.788±0.004  0.807±0.006
oracle               0.783       0.796       0.803 
full scan            0.858                      
```

## Merged-map PRECISION

```
policy                 10%        25%        50%    (merged-map precision, mean ± std over seeds)
coarse only          0.802                      
random           0.800±0.001  0.796±0.002  0.792±0.003
ndbi_rank            0.797       0.798       0.797 
ndvi_low_rank        0.801       0.799       0.799 
uncertainty          0.796       0.797       0.788 
ridge_ranker         0.796       0.791       0.786 
onestep_reinforce 0.801±0.002  0.798±0.002  0.794±0.003
dqn              0.800±0.001  0.798±0.001  0.795±0.002
oracle               0.808       0.813       0.815 
full scan            0.784                      
```

## Verdict (computed from the numbers above)

Verdict (computed from the numbers above):
  Fine U-Net everywhere improves F1 by +0.0377 over coarse only (0.7814 -> 0.8191); that is the most any tile selection can recover.
  budget 10%: DQN F1 0.7862 (+/-0.0013 over seeds) recovers 13% of the coarse-to-fine gap; best non-RL baseline is ridge_ranker at 0.7857, so DQN is within the seed spread of it (+0.0005).
  budget 25%: DQN F1 0.7929 (+/-0.0017 over seeds) recovers 30% of the coarse-to-fine gap; best non-RL baseline is uncertainty at 0.7930, so DQN is within the seed spread of it (-0.0002).
  budget 50%: DQN F1 0.8007 (+/-0.0024 over seeds) recovers 51% of the coarse-to-fine gap; best non-RL baseline is uncertainty at 0.8071, so DQN is below it (-0.0064).
