# Using uncertainty measures
When you present unlabelled examples for the ActiveLearner, it finds you the most *useful* example and presents it for you to be labelled. This is done by first calculating the uncertainty of prediction for each example and select an instance based on the uncertainties. The thing is, there are several ways to measure uncertainty. modAL was built to make it really easy for you to plug them into your active learning pipeline. Even your own custom built ones.

## The ```modAL.uncertainty``` module

### ```classifier_uncertainty```

```classifier_uncertainty(classifier, X)```

Classification uncertainty of the classifier for the provided samples

**Parameters**  
```classifier```: sklearn classifier object, for instance ```sklearn.ensemble.RandomForestClassifier```  
The classifier for which the uncertainty is to be measured

```X```: ```numpy.ndarray``` of shape ```(n_samples, n_features)```  
The samples for which the uncertainty of classification is to be measured

**Returns**  
```uncertainty```: ```numpy.ndarray``` of shape ```(n_samples, 1)```  
Classifier uncertainty, which is ![unc], where ![yhat] is the prediction of the classifier for the instance ![x]

[unc]: https://chart.apis.google.com/chart?cht=tx&chl=1-P(\hat{y}|x)
[yhat]: https://chart.apis.google.com/chart?cht=tx&chl=\hat{y}
[x]: https://chart.apis.google.com/chart?cht=tx&chl=x

***

### ```classifier_margin```

```classifier_margin(classifier, X)```
Classification margin uncertainty of the classifier for the provided samples uncertainty measure takes the first and second most likely predictions takes the difference of their probabilities, which is the margin

**Parameters**  
```classifier```: sklearn classifier object, for instance ```sklearn.ensemble.RandomForestClassifier```  
The classifier for which the uncertainty is to be measured

```X```: ```numpy.ndarray``` of shape ```(n_samples, n_features)```  
The samples for which the uncertainty of classification is to be measured

**Returns**  
```margin```: ```numpy.ndarray``` of shape ```(n_samples, 1)```  
Margin uncertainty, which is the difference of the probabilities of first and second most likely predictions

***

### ```classifier_entropy```

```classifier_entropy(classifier, X)```  
Entropy of predictions of the for the provided samples

**Parameters**  
```classifier```: sklearn classifier object, for instance ```sklearn.ensemble.RandomForestClassifier```  
The classifier for which the prediction entropy is to be measured

```X```: ```numpy.ndarray``` of shape ```(n_samples, n_features)```  
The samples for which the prediction entropy is to be measured

**Returns**  
```entr```: numpy.ndarray of shape ```(n_samples, 1)```
Entropy of the class probabilities
