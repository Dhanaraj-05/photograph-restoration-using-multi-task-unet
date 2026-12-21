# Synthetic Image Degradation Restoration and Scratch Detection Using Multi-Task U-Net

A Python deep learning project that restores synthetically damaged photographs and locates scratches with a shared U-Net encoder and two output branches. A Streamlit app lets you upload a photograph, compare the restored image with the original and inspect the predicted scratch map.

## Problem Statement

Old photographs can contain scratches, dust, fading, blur and noise. Removing these effects manually can be time-consuming. This project explores whether a single model can restore the full image while also identifying scratch pixels. Synthetic damage provides paired clean images and known scratch masks for training.

## Dataset

The clean source photographs come from [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/).

| Split | Source | Images |
| --- | --- | ---: |
| Training | [DIV2K_train_HR.zip](http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip) | 800 |
| Validation | [DIV2K_valid_HR.zip](http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip) | 100 |

Extract the PNG files into `dataset/original/train/` and `dataset/original/validation/` respectively. The notebook generates 20 crops per source image, producing 16,000 training and 2,000 validation patches with matching clean images, damaged images and scratch masks. Generated patches are saved under `dataset/patches/`.

DIV2K is provided for academic research purposes and image copyrights belong to their original owners. See the [dataset terms and citation](https://data.vision.ee.ethz.ch/cvl/DIV2K/) before using or redistributing images. The full dataset is excluded from this project.

## Tools & Technologies

- Python 3.10
- TensorFlow 2.10 and Keras
- NumPy and Pillow
- OpenCV for optional crack preprocessing
- Streamlit for the interactive app
- Matplotlib, Pandas and Jupyter Notebook for analysis and visualization

## Project Workflow

1. Read clean DIV2K photographs and crop them into 128 × 128 patches.
2. Generate synthetic scratches, dust, noise, blur and fading. Record scratch locations in binary masks.
3. Train a shared U-Net encoder with a restoration decoder and a scratch-localization decoder.
4. Evaluate restored patches against clean targets and predicted scratch pixels against the original masks.
5. Restore full photographs using overlapping patches and average their predictions.
6. View comparisons and scratch overlays in Streamlit, then download the results.

## Results

Saved notebook results at a scratch threshold of 0.5 on 2,000 synthetic validation patches:

| Restoration metric | Damaged | Restored |
| --- | ---: | ---: |
| MAE ↓ | 0.0724 | 0.0183 |
| PSNR ↑ | 20.18 dB | 32.52 dB |
| SSIM ↑ | 0.690 | 0.905 |

| Scratch metric | Original thin masks | Dilated masks |
| --- | ---: | ---: |
| Precision | 41.8% | 98.2% |
| Recall | 98.4% | 98.0% |
| F1 | 58.7% | 98.1% |
| IoU | 41.5% | 96.2% |

The model was trained with dilated masks. Against thin masks, it finds most scratch pixels and also marks surrounding pixels. The two columns use different reference masks. These are validation results from the saved notebook, including one separate full-photograph example.

MAE measures average pixel error. PSNR measures pixel error in decibels. SSIM measures structural similarity. Precision is the share of predicted scratch pixels that are correct. Recall is the share of actual scratch pixels found. F1 balances precision and recall. IoU measures the overlap of predicted and true scratch areas.

## Visuals

### Model architecture
![Multi-task U-Net architecture](visuals/multitask_unet_architecture.png)

### Synthetic damage and masks
![Clean, damaged and mask patches](visuals/synthetic_damage_and_masks.png)

### Patch restoration
![Patch comparison](visuals/patch_restoration_comparison.png)

### Full photograph evaluation
![Full photograph evaluation](visuals/full_photo_evaluation.png)

### Training curves
![Restoration loss](visuals/restoration_training_loss.png)
![Combined training and validation loss](visuals/combined_training_validation_loss.png)

### App screenshots
![Before and after comparison](visuals/app_before_after.png)
![Scratch localization](visuals/app_scratch_localization.png)

## Project Folder Structure

```text
photograph-restoration/
├── dataset/
│   ├── original/
│   │   ├── train/          # Source images downloaded separately
│   │   └── validation/     # Source images downloaded separately
│   └── samples/            # Five sample photographs in the local copy
├── notebook/
│   └── damage_aware_multi_task_CNN.ipynb
├── model/
│   ├── best_multitask_unet.weights.h5
│   ├── best_multitask_unet.keras
│   └── training_history.json
├── visuals/
│   ├── app_scratch_localization.png
│   ├── app_before_after.png
│   ├── full_photo_evaluation.png
│   ├── patch_restoration_comparison.png
│   ├── restoration_training_loss.png
│   ├── combined_training_validation_loss.png
│   ├── multitask_unet_architecture.png
│   └── synthetic_damage_and_masks.png
├── documentation/
│   └── project_report.pptx
├── .gitignore
├── app.py
├── pipeline.py
├── requirements.txt
└── README.md
```

GitHub does not display empty folders by themselves. The included `.gitkeep` files retain the training and validation folders. Large generated data and model binaries are ignored by default. Keep the full model available locally in `model/` or download it from your chosen release storage. Review image permissions before publishing sample images or screenshots.

## How to Run

From the project folder in PowerShell, create an environment and install the dependencies.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Ensure `model/best_multitask_unet.keras` is present, then start the app.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Upload a JPG or PNG and select **Restore photograph**. Adjust the scratch threshold to change the displayed mask. Optional crack repair changes the input, so restore again after changing it.

To train or inspect the notebook, download the DIV2K images into the folders above, install Jupyter with `python -m pip install notebook`, and open the notebook from the project root. Run the cells in order. Training and generated patches require substantial time and disk space. Training writes model files into `model/`.

## Recommendations

- Compare training on original thin masks with training on dilated masks using the same validation split.
- Evaluate several unseen full photographs and report variation across images.
- Test on real damaged scans with appropriate permissions and expert review.

## Limitations

- Synthetic damage may differ from damage on historical photographs.
- Validation data was used for checkpoint selection. An independent test set is needed for final generalization estimates.
- Scratch predictions can be wider than the original scratches.
- Restoration may alter fine details. Keep the original photograph and inspect the result.

## Documentation

The [training and evaluation notebook](notebooks/damage_aware_multi_task_CNN.ipynb) contains data preparation, architecture, training and evaluation code. The [pipeline](pipeline.py) contains full-resolution inference and optional crack repair. The [app](app.py) provides the interface.

The full project report is in `documentation/project_report.pptx`.

## Dataset Citation

E. Agustsson and R. Timofte, *NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study*, CVPR Workshops, 2017. See the [DIV2K page](https://data.vision.ee.ethz.ch/cvl/DIV2K/) for citation guidance.

## Author

- **Name:** Dhanaraj A
- **Student ID:** AF05309843
- **Organization:** Anudip Foundation
- **Course:** AIML
- **Batch Code:** ANP-D7444
