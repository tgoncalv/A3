import logging
import os

import numpy as np
import torch
from pytorch_grad_cam import GradCAM, ScoreCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from A3.core.types import ArgsDict
from A3.lib.framework import ClassifierFramework
from A3.lib.model.attacks import AttacksDict
from A3.lib.utils.sampler import sample_images

logger = logging.getLogger("__name__")


def _save_gradcam(
    images: torch.Tensor,  # (B, C, H, W), normalized in [0, 1]
    grayscale_cam: np.ndarray,  # (B, H, W), raw Grad-CAM output
    labels: torch.Tensor,  # (B,)
    name_suffix: str,
    dir: str,  # directory to save
    epoch: int,  # current epoch
) -> None:
    """
    Save raw and overlaid Grad-CAM images using the sample_images utility.

    Args:
        images (torch.Tensor): Batch of input images (B, C, H, W), [0, 1] range.
        grayscale_cam (np.ndarray): Grad-CAM heatmaps (B, H, W), [0, 1] range.
        labels (torch.Tensor): Target labels for each image (B,).
        dir (str): Directory to save images.
        epoch (int): Current epoch for naming.
    """
    os.makedirs(dir, exist_ok=True)

    images = images.detach().cpu()
    grayscale_cam = np.asarray(grayscale_cam)

    heatmap_color = []
    overlay_color = []

    for img_tensor, cam in zip(images, grayscale_cam):
        # --- Convert image to HWC float ---
        img = img_tensor.permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)

        # --- Clip cam ---
        cam = np.clip(cam, 0, 1)

        # --- Render heatmap (CAM API) ---
        heatmap = show_cam_on_image(img, cam, use_rgb=True, image_weight=0.0)

        # heatmap is uint8 HWC in RGB
        heatmap_tensor = (
            torch.from_numpy(heatmap).permute(2, 0, 1).float() / 255.0
        )
        heatmap_color.append(heatmap_tensor)

        # --- Render overlay ---
        overlay = show_cam_on_image(img, cam, use_rgb=True, image_weight=0.5)
        overlay_tensor = (
            torch.from_numpy(overlay).permute(2, 0, 1).float() / 255.0
        )
        overlay_color.append(overlay_tensor)

    sample_images(
        img_batch=torch.stack(heatmap_color),  # (B, 3, H, W)
        img_dir=dir,
        img_name=f"gradcam_heatmap_{name_suffix}",
        epoch=epoch,
    )
    sample_images(
        img_batch=torch.stack(overlay_color),  # (B, 3, H, W)
        img_dir=dir,
        img_name=f"gradcam_overlay_{name_suffix}",
        epoch=epoch,
    )


def sample_gradcam(
    images: torch.Tensor,
    labels: torch.Tensor,
    model: ClassifierFramework,
    args: ArgsDict,
    attackers: AttacksDict = {},
):
    epoch = args.current_epoch
    model.eval()
    model.net.mode_stochastic = False
    device = model.device
    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    savedir = os.path.join(args.img_dir, "gradcam")
    targets = [ClassifierOutputTarget(_l.item()) for _l in labels]

    def _save_nat_adv_gradcam(input: torch.Tensor, name_suffix: str):
        # update Grad-CAM with the current model and target layers
        # as it can change when activating/deactivating A3M
        target_layers = model.net.get_gradcam_target_layers()
        logger.info(f"Computing Grad-CAM with {target_layers=}")
        cam = ScoreCAM(model=model.net, target_layers=target_layers)
        # cam = GradCAM(model=model.net, target_layers=target_layers)
        grayscale_cam = cam(
            input_tensor=input,
            targets=targets,  # pyright: ignore[reportArgumentType]
        )
        _save_gradcam(
            images=input,
            grayscale_cam=grayscale_cam,
            labels=labels,
            name_suffix=f"nat_{name_suffix}",
            dir=os.path.join(savedir, "nat"),
            epoch=epoch,
        )
        if model.adversarial is not None:
            input = model.adversarial(input, labels)
            cam = ScoreCAM(model=model.net, target_layers=target_layers)
            # cam = GradCAM(model=model.net, target_layers=target_layers)
            grayscale_cam = cam(
                input_tensor=input,
                targets=targets,  # pyright: ignore[reportArgumentType]
            )
            _save_gradcam(
                images=input,
                grayscale_cam=grayscale_cam,
                labels=labels,
                name_suffix=f"adv_{name_suffix}",
                dir=os.path.join(savedir, "adv"),
                epoch=epoch,
            )

    # save raw input
    sample_images(
        img_batch=images,
        img_dir=savedir,
        img_name="input",
        epoch=epoch,
    )
    # vanilla model
    model.set_mask(att=False, amp=False)
    _save_nat_adv_gradcam(images, "")
    # attenuation / amplification
    model.set_mask(att=True)
    _save_nat_adv_gradcam(images, "att")
    model.set_mask(amp=True)
    _save_nat_adv_gradcam(images, "amp")
