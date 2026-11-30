1) What is the difference between AlexNet and VGG in the training results? Can you explain these results in terms of the architectures?:

:AlexNet performs slightly better than VGG in these results. AlexNet achieved 93% training accuracy, compared to around 91% for VGG. VGG showed more signs of overfitting, 
with its validation loss increasing while training loss continued to decrease. Here AlexNet is smaller, with 3 convolutional layers and VGG13 is deeper, with 8 convolutional layers.
VGG can learn more complex features, its larger number of parameters makes it to overfit on a small medical image dataset.


2) What are some possible issues with the training process of the ResNet? Hint: compare the number of parameters of the three models (sum(p.numel() for p in model.parameters())) with the size of the training set, and look at the size of the feature maps after each stage for a 28x28 input.


:ResNet has 23550795 parameters, something similar to VGG13 , but much more than AlexNet. This makes ResNet more heavy to compute and increases the risk of overfitting on a small dataset.
Also, ResNet performs repeated downsampling on the 28×28 input images, reducing the feature maps approximately from 28×28 finaly to 1×1. This may lead to lose of some spatial information.


3) What differences do you observe in the training and validation loss curves when using data augmentation? Plot the training and validation loss curves for both cases (cell below).

:Without data augmentation, both training and validation loss decrease steadily, and validation accuracy reaches around 85%.
With data augmentation, training loss decreases slowly,but validation loss increases and fluctuates. Validation accuracy also remains very low.
This tells the augmentation is too much or not suitable for the medical images, making it difficult for the model to learn useful features.


4) What are the advantages and disadvantages of using SGD and Adam optimizer?

:SGD is simple and uses less memory compared to Adam and can provide better generalization, but it usually requires more training time and proper learning rate selection. 
Adam adjusts the learning rate for each parameter, allowing faster and more stable training, especially in the early stages. However, Adam requires more memory.
while SGD with momentum can achieve better perf when properly tuned.


5) Compare the three transfer learning experiments (and the VGG results from earlier in this notebook). Which approach works best on OrganSMNIST, 
and why? When would you prefer to freeze the pre-trained layers instead of fine-tuning the whole model?

:Fine tuning the pretrained resnet performed the best on OrganSMNIST having val accuracy of arounf 92%. 
Training from scratch reached around 89% accuracy, while freexing layers performed the worst at around 72% val accuracy.
VGG13 model achieved an accuracy of around 87%.
Fine tuning is more effective since the pretrained model already has learned features from the ImageNet dataset and by updating all layers, 
it will be able to adapt them to medical images. Freezing the layers results in poor performance since the pretrained features cannot be
adapted to medical images.