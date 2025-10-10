SPOP: Self-Supervised Pansharpening Network Constrained by Orthogonal Space Projection Prior

Paper status: Accepted by IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (JSTARS).
Code: Will be released in this repository.

Overview

This repository will host the official implementation of SPOP (Self-Supervised Pansharpening Network Constrained by Orthogonal Space Projection Prior).
SPOP integrates an orthogonal space projection prior into a self-supervised pansharpening framework, aiming to simultaneously ensure high spatial detail and spectral fidelity, with strong cross-sensor generalization.

Method (brief)

Orthogonal Space Projection Prior: Projects features onto an orthogonal subspace to decouple spatial and spectral components, constraining the fusion to respect sensor-consistent structures.

Self-Supervised Training: Uses degradation-based supervision without HRMS ground truth, enabling broad applicability across sensors/datasets.

A complete description will be provided with the code release (training scripts, configs, and evaluation protocol).

<img width="1335" height="684" alt="image" src="https://github.com/user-attachments/assets/60c7aad4-edc1-4d1c-872f-25af93572024" />

📑 Citation

If you use SPOP, build upon its ideas, or include it as a comparison method, please cite:

IEEE style

Q. Zhou, Q. Guo, Y. Tian and L. Yu, “Self-Supervised Pansharpening Network Constrained by Orthogonal Space Projection Prior,” IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2025, doi: 10.1109/JSTARS.2025.3619391.

BibTeX

@article{Zhou2025SPOP,
  author  = {Zhou, Q. and Guo, Q. and Tian, Y. and Yu, L.},
  title   = {Self-Supervised Pansharpening Network Constrained by Orthogonal Space Projection Prior},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year    = {2025},
  doi     = {10.1109/JSTARS.2025.3619391}
}
