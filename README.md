# rt-hmp-dmgnn

Minimal runtime subset and `BaseProcessor` wrapper of **DMGNN** (Dynamic Multiscale Graph Neural Networks) for the [**RT-HMP**](https://github.com/MichaelVanuzzo/rt-hmp) framework (`rt_hmp_utils`).

> **Note:** Training, dataset preprocessing, and offline evaluation scripts from the upstream repository have been omitted here to keep this submodule lightweight for real-time inference. For the full upstream codebase, see [limaosen0/DMGNN](https://github.com/limaosen0/DMGNN).

## Overview

- **Wrapper class:** `real_time/dmgnn_rt_processor.py` (`DmgnnProcessor`)
- **Backbone:** `unique_net/net/model.py` (`Model` with Multiscale Graph Computational Units and graph-based GRUs)
- **Representation:** Joint rotations (`forward_kinematic_in_process() -> False`), supporting `smpl` (AMASS) and `h36m` layouts
- **Default real-time setup (paper):** 50 input frames (2 s) → 25 predicted frames (1 s) at 25 fps

## Configuration & Pre-trained Weights

Configuration templates for AMASS (SMPL) are provided in `real_time/config_amass_25.yaml` (25 fps) and `real_time/config_amass_60.yaml` (60 fps). Update the `weights` field to point to your `.pt` checkpoint.

Pre-trained AMASS weights are **not** distributed via Git. Instructions to request access to the pre-trained weights used in the paper are provided in the main [**RT-HMP repository**](https://github.com/MichaelVanuzzo/rt-hmp).

## Credits & Original Paper

This repository contains code adapted from [limaosen0/DMGNN](https://github.com/limaosen0/DMGNN). Original acknowledgements include [st-gcn](https://github.com/yysijie/st-gcn), [human-motion-prediction](https://github.com/una-dinosauria/human-motion-prediction), and [Convolutional-Sequence-to-Sequence-Model-for-Human-Dynamics](https://github.com/chaneyddtt/Convolutional-Sequence-to-Sequence-Model-for-Human-Dynamics).

If you use DMGNN, please cite the original CVPR 2020 paper:

```bibtex
@inproceedings{li2020dynamic,
  title     = {Dynamic Multiscale Graph Neural Networks for 3D Skeleton Based Human Motion Prediction},
  author    = {Li, Maosen and Chen, Siheng and Zhao, Yangheng and Zhang, Ya and Wang, Yanfeng and Tian, Qi},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {211--220},
  year      = {2020}
}
```

## Citation (RT-HMP)

If you use this real-time integration or the RT-HMP framework, please also cite:

```bibtex
@article{vanuzzo2026rthmp,
  title   = {RT-HMP: A Modular and Extensible Framework for Real-Time Human Motion Prediction},
  author  = {Vanuzzo, Michael and Amadio, Fabio and Guidolin, Mattia and Ivaldi, Serena and Reggiani, Monica},
  journal = {IEEE Robotics and Automation Letters},
  volume  = {11},
  number  = {11},
  pages   = {13207--13214},
  month   = {nov},
  year    = {2026},
  doi     = {10.1109/LRA.2026.3737043}
}
```

## License

MIT License — see [LICENSE](LICENSE) (original copyright by Maosen Li; RT-HMP real-time wrapper extensions by Michael Vanuzzo).
