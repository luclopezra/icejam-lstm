# Third-party files (not covered by the MIT licence)

| File | Content | Used by |
|---|---|---|
| `trained_model.pkl` | Emulator of the stochastic ice-jam model: AdaBoost.R2 regressor (scikit-learn 1.6.1) that predicts the water level at the Athabasca–Clearwater confluence from 14 inputs | `config/icejam_config.yaml` (`model_file`) |
| `toe.xlsx` | RIVICE cross-sections of the modelled reach (50 m apart, from Cascade Rapids) | `config/icejam_config.yaml` (`sections_file`) |

Cite:

Kowshal, A., Das, A., & Lindenschmidt, K.-E. (2025). Ice-jam flood predictions
using an interpretable machine learning approach. *Environmental Modelling &
Software*, 192, 106534. https://doi.org/10.1016/j.envsoft.2025.106534

Load the emulator with scikit-learn 1.6.1; other versions may refuse the file
or give different predictions.
