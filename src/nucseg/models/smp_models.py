"""Fallback: library implementations from segmentation_models_pytorch.

OWNER: M2
STATUS: implemented (thin wrapper) — use only if a self-written model fails
(Rủi ro 3) or for the pretrained-encoder variant (Rủi ro 2). If used, ALL four
architectures must use the SAME encoder, and the report must cite the library.

smp offers: FPN/Unet/UnetPlusPlus/... but no FCN and no Attention U-Net with
gates exactly as in Oktay et al. -> for those two keep our own code with the
pretrained encoder plugged in, or document the substitute clearly.
"""

from __future__ import annotations

from nucseg.models import MODELS

_SMP_ARCHS = {"smp_unet": "Unet", "smp_unetpp": "UnetPlusPlus", "smp_fpn": "FPN",
              "smp_deeplabv3p": "DeepLabV3Plus"}


def _make(arch: str):
    def factory(in_channels: int = 3, num_classes: int = 3, encoder_name: str = "resnet34",
                encoder_weights: str | None = "imagenet", **kwargs):
        try:
            import segmentation_models_pytorch as smp
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pip install segmentation-models-pytorch") from exc
        return getattr(smp, arch)(encoder_name=encoder_name, encoder_weights=encoder_weights,
                                  in_channels=in_channels, classes=num_classes, **kwargs)

    return factory


for _name, _arch in _SMP_ARCHS.items():
    MODELS.register(_name)(_make(_arch))
