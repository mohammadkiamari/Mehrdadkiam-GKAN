# GKAN: Graph Kolmogorov-Arnold Networks

A PyTorch implementation of [GKAN: Graph Kolmogorov-Arnold Networks](https://arxiv.org/abs/2406.06470)
(Kiamari, Kiamari and Krishnamachari, 2024), with a GCN baseline and the paper's Cora experiments.
It was written from the paper alone and has not been compared with the authors' code.

| Model | Layer rule |
|---|---|
| GKAN Architecture 1 | `H' = KANLayer(Â H)` (aggregate, then KAN) |
| GKAN Architecture 2 | `H' = Â KANLayer(H)` (KAN, then aggregate) |
| GCN | `H' = ReLU(Â H W + b)`, no activation on the last layer |

`Â` is the symmetrically normalized adjacency matrix with self-loops. Each KAN edge computes
`w_b * silu(x) + w_s * spline(x)`, where the spline has grid size `g` and degree `k`.

## Usage

```bash
pip install -e ".[experiments,test]"
pytest
python experiments/run.py      # about 15 minutes on 4 CPU cores
python experiments/report.py   # writes RESULTS.md and the figures
```

```python
from gkan import GKAN
from gkan.data import load_cora
from gkan.train import TrainConfig, train

data = load_cora(num_features=100)  # downloads Cora on first use
model = GKAN([100, 16, data.num_classes], architecture=1, grid_size=10, degree=1)
result = train(model, data, TrainConfig())
print(result.best["test_acc"])
```

## Results

Test accuracy in %, mean ± standard deviation over 10 seeds. [RESULTS.md](experiments/RESULTS.md)
has the full tables, including the grid, degree and hidden-size sweeps.

| Features | Model | Parameters | Paper | Matched | Tuned |
|---:|---|---:|---:|---:|---:|
| 100 | GCN (h=205) | 22,147 | 53.50 | 48.0 ± 0.7 | **60.3 ± 0.7** |
| 100 | Arch. 1 (k=1, g=10, h=16) | 22,279 | 59.32 | **58.8 ± 2.3** | 59.8 ± 1.8 |
| 100 | Arch. 2 (k=1, g=10, h=16) | 22,279 | 61.48 | 53.6 ± 2.0 | 55.6 ± 1.1 |
| 100 | Arch. 1 (k=2, g=9, h=16) | 22,279 | 56.76 | 56.8 ± 2.0 | 59.6 ± 1.7 |
| 100 | Arch. 2 (k=2, g=9, h=16) | 22,279 | **61.76** | 54.1 ± 1.5 | 56.3 ± 1.1 |
| 200 | GCN (h=104) | 21,639 | 61.24 | 53.7 ± 0.8 | **69.1 ± 0.6** |
| 200 | Arch. 1 (k=2, g=2, h=17) | 21,138 | 63.58 | 53.6 ± 2.3 | 58.0 ± 5.6 |
| 200 | Arch. 2 (k=2, g=2, h=17) | 21,138 | 64.10 | 38.2 ± 4.8 | 62.7 ± 2.2 |
| 200 | Arch. 1 (k=1, g=2, h=20) | 20,727 | 67.44 | **54.6 ± 5.3** | 61.2 ± 2.7 |
| 200 | Arch. 2 (k=1, g=2, h=20) | 20,727 | **67.66** | 43.6 ± 5.8 | 64.2 ± 1.1 |

- **Matched** uses settings inferred from the paper's figures: 100 epochs, learning rate 0.01,
  weight decay 5e-4, and each document divided by its total word count.
- **Tuned** trains for 200 epochs and picks input scaling, learning rate and weight decay for each
  model by validation loss, from the same 8 combinations.

What reproduces, and what does not:

- All parameter counts in the paper are reproduced exactly.
- With 100 features and the matched settings, GKAN beats GCN by 6 to 11 points and learns faster,
  as in the paper's Figures 2 and 3. With 200 features there is no such lead: Architecture 1 is
  level with GCN and Architecture 2 is behind it.
- The lead at 100 features comes largely from an undertrained GCN. Small inputs slow the GCN down, and its loss is still
  falling at epoch 100. After tuning, GCN is level with the best GKAN at 100 features and about
  5 points ahead at 200.
- The paper finds Architecture 2 generally better. Here Architecture 1 is better at 100 features,
  and at 200 features the order depends on the settings.
- In the sweeps, degree 1 is best, as in the paper. Grid sizes 7 and 11 perform alike here, where
  the paper finds 7 best.

![GCN and GKAN training curves](experiments/comparison.png)

![Effect of grid size, degree and hidden size](experiments/sweeps.png)

## Where the paper is ambiguous

- **Split.** The text gives 1000/200/300 training, validation and test nodes, but also says 20
  labels per class. In the figures, accuracy first plateaus near 0.29 (training) and 0.31 (test).
  Those are the majority-class shares of nodes 0-139 (0.293) and 500-1499 (0.309) of
  `cora.content`, the split used by [pygcn](https://github.com/tkipf/pygcn). This is the default
  here (`split="figures"`). `split="text"` draws random 1000/200/300 splits, and its results are in
  RESULTS.md.
- **Training settings.** The paper gives no optimizer, learning rate, weight decay or input
  scaling. The matched values are guesses based on the curves.
- **Reported epoch.** The paper does not say which epoch its accuracies come from. Here it is the
  epoch with the lowest validation loss.
- **Grid updates.** The paper only says that grids follow the activations. Here every grid is refit
  every 5 epochs until epoch 50, with uniform knots.
- **Binary inputs.** Without row normalization, Architecture 2's first layer sees only 0 and 1, so
  its edge functions can do no more than a linear layer with a bias.
