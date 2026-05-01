# On-Policy Distillation Methods Evolution

## OPD → SDPO → OPSD → SDFT

Evolution of On-Policy Distillation methods for LLM post-training.

## Methods Overview

| Method | Teacher Source | Distillation Type | External Dependencies |
|--------|---------------|-------------------|:--------------------:|
| **OPD** | External Teacher | Sample-level | ✅ Teacher Model |
| **SDPO** | Self (old policy) | Preference-level | ✅ Reward Model |
| **OPSD** | Self (old policy) | Sample-level (on-policy) | ❌ None |
| **SDFT** | Self (old policy) | Logit-level | ❌ None |

## Key Formulas

### OPD (Online Policy Distillation)
$$
\mathcal{L}_{\text{OPD}}(\theta) = -\mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_{\text{teacher}}}[\log \pi_{\theta}(y \mid x)]
$$

### SDPO (Self-Distillation with DPO)
$$
\mathcal{L}_{\text{SDPO}}(\theta) = -\mathbb{E}\left[\log \sigma\left(\beta \log \frac{\pi_{\theta}(y_w)}{\pi_{\text{ref}}(y_w)} - \beta \log \frac{\pi_{\theta}(y_l)}{\pi_{\text{ref}}(y_l)}\right)\right]
$$

### OPSD (Online Policy Self-Distillation)
$$
\mathcal{L}_{\text{OPSD}}(\theta) = D_{\text{KL}}(\pi_{\theta_{\text{old}}} \,\|\, \pi_{\theta})
$$

### SDFT (Self-Distillation Fine-Tuning)
$$
\mathcal{L}_{\text{SDFT}}(\theta) = \tau^2 \cdot D_{\text{KL}}(q_{\tau}(\cdot \mid x) \,\|\, \pi_{\theta}(\cdot \mid x))
$$

## Code

See [onpolicy_distill.py](onpolicy_distill.py) for PyTorch implementations.

## Project Structure

```
├── README.md
├── onpolicy_distill.py    # Implementation of all 4 methods
├── requirements.txt
└── examples/
    └── train.py           # Example training script
```
