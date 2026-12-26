# Lab 5: Brain tumour segmentation

**Group:** Abren and Lalith Rahul  

## Approach

We trained a 2D U-Net to segment whole tumour versus background using
four MRI channels: FLAIR, T1w, T1gd and T2w. We used the supplied
preprocessed data and split: 388 training patients and 96 validation
patients.

All three experiments used Adam with learning rate 0.001, batch size 32
and three training epochs on CUDA. The best checkpoint was selected
using mean validation Dice per patient.

We compared:
- Binary cross-entropy (BCE).
- Dice plus cross-entropy (DiceCE).
- DiceCE with random flips and intensity scaling.

Spatial augmentation was applied to both images and masks. Intensity
scaling was applied only to images. We plotted augmented samples to
check their alignment. Both DiceCE experiments used seed 42.

## Results

Metrics were calculated over each complete patient volume and then
averaged across the 96 validation patients. Predictions used a probability
threshold of 0.5. HD95 used the preprocessed voxel spacing:
1 mm through-plane and 2 mm in-plane.

| Experiment | Dice | Precision | Recall | HD95 (mm) |
|---|---:|---:|---:|---:|
| BCE | 0.7401 | 0.9124 | 0.6622 | inf |
| DiceCE | 0.8713 | 0.8941 | 0.8585 | 26.83 |
| DiceCE + augmentation | 0.8729 | 0.8669 | 0.8883 | 32.32 |

![Training loss and validation Dice](results/training_comparison.png)

Per-patient measurements, training logs and the summary table are saved
in the results folder.

## Discussion

The augmented DiceCE model achieved the highest Dice among the current
saved checkpoints. Augmentation produced a small Dice increase and
higher recall, but lower precision and worse HD95 than DiceCE alone.
It therefore did not improve every aspect of segmentation.

The infinite baseline HD95 indicates an empty prediction or target for
at least one patient. These cases were retained in the reported mean.
Training losses use different objectives, so their numerical values
cannot directly rank the models.

These were short experiments using one validation split. An earlier
preliminary BCE run reached Dice 0.8808, but its checkpoint was later
replaced. The table and figure describe the currently saved runs.
The results therefore do not establish that DiceCE consistently
outperforms BCE across different initializations.