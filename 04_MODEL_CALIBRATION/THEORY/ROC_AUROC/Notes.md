## ROC and AUROC

### Where it helps?

It helps visualise the impact of picking a threshold to choose a class, e.g. > 0.6 is mel 

### What is it? ROC curve

A plot of
- (TPR) True positive rate at Y axis = TP/All positives
- (FPR) False positive rate at X axis = FP/All negatives

So from 0 to 1 with a step (classification threshold), we do (x, y) = (FPR, TPR) creating a curve

>So ROC curve visualizes all possible thresholds
>
>Whereas Misclassification rate is error rate for a single threshold

We want a classifier that, having high TPR, manages to keep a near 0 FPR. That is a curve hugging the upper and left plot.

![tpr_fpr](../ASSETS/tpr_fpr.png)

### What is it? AUROC

We want to quantify the performance of a classifier and give a higher score to a classifier that has a better ROC curve. Split the classes better.

So AUROC is the percentage of the whole plot that is under the ROC curve (1 = perfect, 0.5 = random)

A straight line from bottom left to top right is completely random, therefore a curve closer to that line is a worse classifier.  

AUC represents the probability that a classifier will rank a randomly chosen positive observation higher than a 
randomly chosen negative observation. It does not depend on the class ratio, so it is useful with datasets with highly unbalanced classes.

![AUROC_example](../ASSETS/AUROC_example.png)

we have, for each class the predicted probabilities (1vs all for multiclass, so mel or not mel, ...etc)

Reference: 

- [An introduction to ROC analysis](https://people.inf.elte.hu/kiss/13dwhdm/roc.pdf)
- [Nice Visualization I found](https://www.navan.name/roc/)