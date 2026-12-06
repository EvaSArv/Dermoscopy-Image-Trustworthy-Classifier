## Reliability Diagram

### How to create?

- On x axis

    we have the propability of a class so 0-1.

    With an interval, eg. 0,1 we split the predictions into bins [0.0, 0.1, 0.2, ..., 1].
    
    We look into our samples and making a prediction for each one, we take the precentage of the prediction and add it to that particular bin.

    ![bins](../ASSETS/RD_bins.png)

- On y axes

    we need to calculate the accuracy of each bin, so we sum the predictions of each sample that fall into that particular bin and devide it by the number of bin members and plot it.

    ![RD_bin_accuracy](../ASSETS/RD_bin_accuracy.png)

    we then do exactly the same thing for the confidence of that particular bin, again devided by the number of bin members.
    ![RD_bin_confidence](../ASSETS/RD_bin_confidence.png)

    ![RD](../ASSETS/RD.png)

we want accuracy to be close to the confidence, ideally same. So close to the 45deg line from bottom left to top right.

### What we reporting, is there a metric?

The gap between confidence and accuracy is the `Expected Calibration Error (ECE)`, this is the metric
reported from the Reliability diagram.

So subtract the confidence from the accuracy for that particular bin multiplyed by the bin member ammount and devided by the total
samples, then sum all of the results.

![ECE](../ASSETS/ECE.png)

### what makes the ECE increase?

1. Bigger Depth
2. Bigger Width
3. Using batch Normalization
4. Using less weight decay
5. Disconnect between the Negative Log Likelyhood (NLL) and Test error (0/1 loss)

![ECE_causes](../ASSETS/ECE_causes.png)
![ECE_causes2](../ASSETS/ECE_causes_2.png)

### What can we do?

1. We could just retrain using different hyper params and look into NLL, but it takes time
2. Do temperature scaling, no retrain
	
	- we get the logits before the prediction precentage (pass throught softmax in the last layer) for each image
	- divide the logits by a number T > 0
	- pass it through the softmax to get new calibrated confidence
	
![Temperature_scaling](../ASSETS/Temperature_scaling.png)

- κ is class index
- zi is the logit
- σμ is softmax

![Temperature_scaling_benefits](../ASSETS/Temperature_scaling_benefits.png)

#### How to calculate T?

we calculate T using the validation NLL and optimize that.


Referance: [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)