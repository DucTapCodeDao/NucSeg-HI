# Tài liệu tham khảo

## Dữ liệu
- Kumar et al., "A Dataset and a Technique for Generalized Nuclear Segmentation for Computational Pathology", IEEE TMI 2017 (MoNuSeg, AJI). https://monuseg.grand-challenge.org/Data/
- Mahbod et al., "NuInsSeg: A fully annotated dataset for nuclei instance segmentation in H&E-stained histological images", Scientific Data 2024. https://zenodo.org/records/10518968
- Naylor et al., "Segmentation of Nuclei in Histopathology Images by Deep Regression of the Distance Map", IEEE TMI 2019 (TNBC). https://zenodo.org/records/2579118
- Gamper et al., PanNuke. https://huggingface.co/datasets/RationAI/PanNuke
- NucFuseRank (2026), so sánh các bộ dữ liệu nhân tế bào. https://arxiv.org/abs/2601.20104
- Tỷ lệ điểm ảnh nhân trên tập test MoNuSeg. https://arxiv.org/abs/2606.07633

## Kiến trúc
- Long, Shelhamer, Darrell, "Fully Convolutional Networks for Semantic Segmentation", CVPR 2015.
- Ronneberger, Fischer, Brox, "U-Net", MICCAI 2015.
- Zhou et al., "UNet++: A Nested U-Net Architecture for Medical Image Segmentation", DLMIA 2018.
- Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas", MIDL 2018.

## Hàm mất mát / chỉ số
- Milletari et al., "V-Net" (Dice loss), 3DV 2016.
- Kervadec et al., "Boundary loss for highly unbalanced segmentation", MIDL 2019.
- Kirillov et al., "Panoptic Segmentation" (PQ), CVPR 2019.
- Graham et al., "HoVer-Net", MedIA 2019 (cách tính AJI/PQ cho nhân tế bào).

## Màu nhuộm / augmentation
- Macenko et al., "A method for normalizing histology slides for quantitative analysis", ISBI 2009.
- Tellez et al., "Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology", MedIA 2019. https://arxiv.org/abs/1902.06543

## Thư viện
- segmentation_models_pytorch, MONAI, albumentations, torchstain, scikit-image.

BibTeX: `report/references.bib`.
