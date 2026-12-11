# Scattered-field PINN for a rectangular meeting room

A self-contained Jupyter notebook that evaluates one trained physics-informed neural network (PINN) of the meeting-room example in

> S. Schoder, A. Furmanová, V. Hruška, *Free-Field and Scattered Sound Field Separation for Improving PINN Training in Three-Dimensional Room Acoustics*, submitted to J. Acoust. Soc. Am.

The network represents the scattered field $p_\mathrm{s}$ in a $5.2 \times 4.0 \times 2.8$ m room with sound-hard walls and a compact source in the room center ($\tilde f = 1.07$, $\tilde s = 0.01$). The total pressure is $p = p_\mathrm{d} + p_\mathrm{s}$, with the free-field solution $p_\mathrm{d}$ of the source known in closed form.

## Contents

| File | |
|---|---|
| `meeting_room_pinn.ipynb` | notebook, stored with its outputs |
| `checkpoint/meeting_room_f107_split_pinn.pt` | network weights (PyTorch `state_dict`, 10 818 parameters, 47 KB) |
| `requirements.txt` | Python packages |
| `LICENSE` | MIT License |
| `CITATION.cff` | citation metadata ("Cite this repository" on GitHub) |

## Usage

```bash
pip install -r requirements.txt
jupyter notebook meeting_room_pinn.ipynb
```

The notebook runs on a CPU in a few seconds and does not need the training code. It

1. rebuilds the network in plain PyTorch and loads the checkpoint,
2. adds the free-field solution $p_\mathrm{d}$ (closed form),
3. compares with the analytic modal solution of the room: NMSE = −25.4 dB in the whole room (Table I of the paper),
4. evaluates the residuals of the Helmholtz equation and of the boundary condition by automatic differentiation,
5. plots the field in three planes through the source (Fig. 5 of the paper),
6. evaluates the pressure at arbitrary positions in the room.

## Model

- Input $(x, y, z)$ in normalized coordinates $[-1, 1] \times [-10/13, 10/13] \times [-7/13, 7/13]$ (length scale 2.6 m); output $(\mathrm{Re}\,p_\mathrm{s}, \mathrm{Im}\,p_\mathrm{s})$.
- Three hidden layers with 32, 64 and 128 neurons, activations $\sin(x)$, $\sin(2x)$, $\sin(4x)$, linear output layer.
- Trained with DeepXDE (PyTorch backend) on the homogeneous Helmholtz equation with the boundary condition $\nabla p_\mathrm{s} \cdot \boldsymbol{n} = -\nabla p_\mathrm{d} \cdot \boldsymbol{n}$; 10 points per wavelength, 20 000 iterations.

Tested with Python 3.10, NumPy 1.26, SciPy 1.12, PyTorch 2.7 and Matplotlib 3.10.

## Citation

If you use this notebook or the trained model, please cite

```bibtex
@article{schoder_free_field_pinn,
  author  = {Schoder, Stefan and Furmanov{\'a}, Aneta and Hru{\v{s}}ka, Viktor},
  title   = {Free-Field and Scattered Sound Field Separation for Improving {PINN} Training in Three-Dimensional Room Acoustics},
  journal = {The Journal of the Acoustical Society of America},
  note    = {Submitted},
}
```

The network was trained with DeepXDE:

```bibtex
@article{lu2021deepxde,
  author  = {Lu, Lu and Meng, Xuhui and Mao, Zhiping and Karniadakis, George Em},
  title   = {{DeepXDE}: A deep learning library for solving differential equations},
  journal = {SIAM Review},
  volume  = {63},
  number  = {1},
  pages   = {208--228},
  year    = {2021},
  doi     = {10.1137/19M1274067},
}
```

## License

The notebook and the trained model are released under the [MIT License](LICENSE).
Copyright (c) 2026 Stefan Schoder, Aneta Furmanová, Viktor Hruška.
