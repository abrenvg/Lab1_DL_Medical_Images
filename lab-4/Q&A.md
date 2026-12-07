1) Compare the Dice score on the training and validation sets. What conclusions can you draw from this? Would you expect the model to improve with more epochs?

:Trained model Dice score on Validation set: 0.8340
Trained model Dice score on Training set: 0.8437.  The small difference in the score shows that the model performs well when applied to new data and has no signs of overfitting.
Training the algorithm for more epochs can be good, if the training and validation loss continue to decline. But, if the validation loss has remained stable, the effect will not be great. The overfitting problem might arise due to high number of epochs.


2) What do you observe from the attention maps in this example? How do they change if you use another target layer, for example `model.bottleneck` or one of the decoder blocks in `model.ups`?


:Here the attention is spread across a larger region during earlier stages of UNET and the heatmaps are blurry for the DOWNs and BOTTLENECK. But as network progresses the heatmaps becomes more clear and specific. For the UPs attention is concentrated in a smaller region and recovers the spatial info well.