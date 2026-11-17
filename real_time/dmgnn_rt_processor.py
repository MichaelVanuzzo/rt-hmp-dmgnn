# processor for the dmgnn model.

import numpy as np
from typing import Optional
from ....base_processor import BaseProcessor

import os
import yaml
import argparse
import torch
from collections import OrderedDict
from hmp_utils import H36MConstants, SmplConstants, BodyModelType
from ..unique_net.net.model import Model


class DmgnnProcessor(BaseProcessor):
    """Real-time processor wrapper for the DMGNN human motion prediction model."""

    def __init__(
        self,
        config_file_path: str,
    ) -> None:
        """
        Initialize DMGNN Processor.

        Args:
            config_file_path: Path to YAML configuration file.
        """

        # Load the config file
        with open(config_file_path, "r") as f:
            yaml_args = yaml.safe_load(f)

        # Parse the arguments
        self.args = argparse.Namespace(**yaml_args)

        # Set the body model type
        layout = self.args.model_args["graph_args_j"]["layout"]
        if layout == "h36m":
            self.body_model_type = "h36m"
        elif layout == "amass":
            self.body_model_type = "smpl"
        else:
            raise NotImplementedError(f"Invalid body model type: {layout}")

        # Set the joints to use based on the body model type
        if self.body_model_type == "h36m":
            joints_to_ignore = [0] + H36MConstants.JOINTS_TO_IGNORE
            joints_to_use = list(set(H36MConstants.KEYPOINTS).difference(set(joints_to_ignore)))
        elif self.body_model_type == "smpl":
            joints_to_use = SmplConstants.KEYPOINTS
        else:
            raise NotImplementedError(f"Invalid body model type: {layout}")

        # Set the dimensions to use
        self.dim_used = [3 * j + k for j in joints_to_use for k in range(3)]

        # Enable CUDA optimizations for better performance
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # Load the model
        self.model = Model(**self.args.model_args)

        self._parameters_init()

        # Load the weights
        weights_path = os.path.expanduser(self.args.weights)
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weights file not found: {weights_path}")
        weights: OrderedDict[str, torch.Tensor] = torch.load(weights_path, weights_only=False)

        # Remove the "module." prefix from the keys if present (created by DataParallel)
        weights = OrderedDict([[k.split("module.")[-1], v.cuda()] for k, v in weights.items()])

        # Load the weights into the model
        self.model.load_state_dict(weights)

        # Move the model to the GPU
        self.model = self.model.cuda()

        # Set the model to evaluation mode
        self.model.eval()

        # NOTE: torch.compile is NOT applied to DMGNN.
        # DMGNN's complex GNN architecture (multi-level graph message passing)
        # causes torch.compile with CUDA graphs to hang during first inference.
        # The CUDA backend optimizations above (cudnn.benchmark, TF32) still apply.

    def _parameters_init(self):
        """
        Initialize graph incidence matrices (adapted from upstream DMGNN REC_processor).
        """
        self.layout = self.args.model_args["graph_args_j"]["layout"]
        if self.layout == "h36m":
            V, W, U = 20, 10, 5
        elif self.layout == "amass":
            V, W, U = 24, 10, 5

        off_diag = {}
        self.relrec = {}
        self.relsend = {}
        for key, dim in zip(["joint", "part", "body"], [V, W, U]):
            off_diag[key] = np.ones([dim, dim]) - np.eye(dim, dim)
            self.relrec[key] = torch.FloatTensor(np.array(self._encode_onehot(np.where(off_diag[key])[1]), dtype=np.float32)).cuda()
            self.relsend[key] = torch.FloatTensor(np.array(self._encode_onehot(np.where(off_diag[key])[0]), dtype=np.float32)).cuda()

    def _encode_onehot(self, labels):
        """
        Encode integer node indices as one-hot vectors (adapted from upstream DMGNN data_tools).
        """
        classes = set(labels)
        classes_dict = {c: np.identity(len(classes))[i, :] for i, c in enumerate(classes)}
        labels_onehot = np.array(list(map(classes_dict.get, labels)), dtype=np.int32)
        return labels_onehot

    def process(
        self,
        rots: np.ndarray,
        trans: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Run DMGNN forward inference on an input joint-rotation sequence."""

        # check number of input frames
        if rots.shape[0] != self.args.source_seq_len:
            raise ValueError(f"The number of input frames ({rots.shape[0]}) does not match the value in the config file ({self.args.source_seq_len}).")

        # get the number of joints
        num_joints = rots.shape[1]

        # reshape to (batch_size=1, frames, num_joints * 3)
        inputs = rots.reshape([1, self.args.source_seq_len, num_joints * 3])

        # select the features to use
        inputs = inputs[:, :, self.dim_used]

        # set encoder and decoder inputs
        encoder_inputs = inputs[:, :-1, :]
        decoder_inputs = inputs[:, -1, :].reshape(1, 1, -1)

        # get the encoder and decoder tensor dicts (creates GPU tensors directly)
        encoder, decoder = self._get_inputs(encoder_inputs, decoder_inputs)

        with torch.no_grad():
            # use the model
            outputs: torch.Tensor = self.model(
                encoder["p"],
                encoder["v"],
                encoder["a"],
                decoder["p"],
                decoder["previous"],
                decoder["previous2"],
                self.args.target_seq_len,
                self.relrec["joint"],
                self.relsend["joint"],
                self.relrec["part"],
                self.relsend["part"],
                self.relrec["body"],
                self.relsend["body"],
                self.args.lamda,
            )

            # remove the batch dimension from outputs (shape=(batch=1, joints_used, frames, 3))
            outputs = outputs.squeeze(0)

            # swap joints and frames dimensions
            outputs = outputs.permute(1, 0, 2)

            # reshape to (frames, joints_used * 3)
            outputs = outputs.reshape(self.args.target_seq_len, -1)

            # convert to numpy
            outputs = outputs.cpu().numpy()

        # create the predicted_rots array
        predicted_rots = np.zeros((self.args.target_seq_len, num_joints * 3))

        # save the outputs in the predicted_rots array in the used dimensions
        predicted_rots[:, self.dim_used] = outputs

        # reshape to (frames, joints, 3)
        predicted_rots = predicted_rots.reshape(self.args.target_seq_len, num_joints, 3)

        return predicted_rots, None

    def _get_inputs(self, encoder_inputs, decoder_inputs):
        """
        Build encoder and decoder tensor dictionaries (adapted from upstream DMGNN REC_processor).
        Compute velocity and acceleration on GPU to avoid redundant CPU computation.
        """
        encoder = {}
        decoder = {}

        # Move position data to GPU first, then compute velocity/acceleration on GPU
        encoder["p"] = torch.from_numpy(encoder_inputs).float().cuda()

        # Compute velocity on GPU (avoids CPU numpy computation + extra CPU→GPU transfer)
        encoder["v"] = torch.zeros_like(encoder["p"])
        encoder["v"][:, 1:, :] = encoder["p"][:, 1:, :] - encoder["p"][:, :-1, :]

        # Compute acceleration on GPU
        encoder["a"] = torch.zeros_like(encoder["p"])
        encoder["a"][:, 1:, :] = encoder["v"][:, 1:, :] - encoder["v"][:, :-1, :]

        decoder["p"] = torch.from_numpy(decoder_inputs).float().cuda()
        decoder["previous"] = encoder["p"][:, -1:, :]  # reuse GPU tensor instead of re-transferring
        decoder["previous2"] = encoder["p"][:, -2:-1, :]  # reuse GPU tensor instead of re-transferring

        return encoder, decoder

    def get_model_frames(self) -> tuple[int, int]:
        return self.args.source_seq_len, self.args.target_seq_len

    def get_framerate(self) -> int:
        return getattr(self.args, "framerate", 25)

    def get_body_model_type(self) -> BodyModelType:
        if self.body_model_type == "h36m":
            return BodyModelType.H36M
        elif self.body_model_type == "smpl":
            return BodyModelType.SMPL
        else:
            raise NotImplementedError(f"Invalid body model type: {self.body_model_type}")

    def forward_kinematic_in_process(self) -> bool:
        return False
