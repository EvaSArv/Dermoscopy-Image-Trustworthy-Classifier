## ROC and AUROC

### Where it helps?

It helps visualise the impact of picking a threshold to choose a class, e.g. > 0.6 is mel 

### What is it? ROC curve

A plot of
- (TPR) True positive rate at Y axid = TP/All positives
- (TNR) True negative rate at X axis = FP/All negatives

So from 0 to 1 with a step (classification threshold), we do (x, y) = (TPR, TNR) creating a curve

>So ROC curve visualized all posible threshols
>
>Whereas Missclassification rate is error rate for a single threshold

We want a classifier that, having high TPR, manages to keep a near 0 TNR. That is a curve hugging the upper and left plot.

![tpr_fpr](../ASSETS/tpr_fpr.png)

### What is it? AUROC

We want to use quantify a performance of a classifier and give higher score to a classifier has a better ROC curve. Split the classes better.

So AUROC is the precentage of the whole plot that is under the AUC curve

A straight line from buttom left to top right is completely random, therefore a curve closer to that line is worse classifier.  

AUC represents a propability where a classifier where a classifier will rank a randonly choosen positive observation to a 
randomly choosen a negative observation. Thus, it is usefull with dataset with highly unbalanced classes.

![AUROC_example](../ASSETS/AUROC_example.png)

we have, for each class the predicted propabilities (1vs all for multiclass, so mel or not mel, ...etc)

Referance: 

- [An introduction to ROC analysis](https://people.inf.elte.hu/kiss/13dwhdm/roc.pdf)
- [Nice Visualization I found](https://www.navan.name/roc/)