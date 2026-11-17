from builtins import range
import numpy as np
from random import shuffle


def softmax_loss_naive(W, X, y, reg):
    """
    Softmax loss function, naive implementation (with loops)

    Inputs have dimension D, there are C classes, and we operate on minibatches
    of N examples.

    Inputs:
    - W: A numpy array of shape (D, C) containing weights.
    - X: A numpy array of shape (N, D) containing a minibatch of data.
    - y: A numpy array of shape (N,) containing training labels; y[i] = c means
      that X[i] has label c, where 0 <= c < C.
    - reg: (float) regularization strength

    Returns a tuple of:
    - loss as single float
    - gradient with respect to weights W; an array of same shape as W
    """
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)

    #############################################################################
    # TODO: Compute the softmax loss and its gradient using explicit loops.     #
    # Store the loss in loss and the gradient in dW. If you are not careful     #
    # here, it is easy to run into numeric instability. Don't forget the        #
    # regularization!                                                           #
    #############################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    num_train = X.shape[0]
    num_classes = W.shape[1]
    
    for i in range(num_train):
    
        #scores
        scores = X[i] @ W
        # stability
        scores = scores - np.max(scores)
    
        #probab
        exp_scores = np.exp(scores)
        probabilities = exp_scores / np.sum(exp_scores)
        #loss
        correct_class = y[i]
        loss += -np.log(probabilities[correct_class])
        #grad
        for j in range(num_classes):
    
            if j == correct_class:
                dW[:, j] += (probabilities[j] - 1) * X[i]
            else:
                dW[:, j] += probabilities[j] * X[i]
    
    # average loss and gradients
    loss = loss / num_train
    dW = dW / num_train  
    #regularization
    loss += reg * np.sum(W * W)
    dW += 2 * reg * W
    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    return loss, dW


def softmax_loss_vectorized(W, X, y, reg):
    """
    Softmax loss function, vectorized version.

    Inputs and outputs are the same as softmax_loss_naive.
    """
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)

    #############################################################################
    # TODO: Compute the softmax loss and its gradient using no explicit loops.  #
    # Store the loss in loss and the gradient in dW. If you are not careful     #
    # here, it is easy to run into numeric instability. Don't forget the        #
    # regularization!                                                           #
    #############################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    num_train = X.shape[0]

   
    scores =  X@W
    
    #stability
    scores = scores - np.max(scores, axis=1, keepdims=True)    
    #softmax probab
    exp_scores = np.exp(scores)
    
    probabilities = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    
   
    #loss
    correct_probs = probabilities[np.arange(num_train), y]
    loss = -np.sum(np.log(correct_probs))
    loss = loss / num_train

    #grad
    probabilities[np.arange(num_train), y] -= 1
    
    dW = np.dot(X.T, probabilities)
    dW = dW / num_train
    
    #regularization
    loss = loss + reg * np.sum(W * W)
    dW = dW + 2 * reg * W

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    return loss, dW
