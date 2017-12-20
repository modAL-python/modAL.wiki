# Using uncertainty sampling
When you present unlabelled examples to an active learner, it finds you the most *useful* example and presents it for you to be labelled. This is done by first calculating the uncertainty of prediction for each example and select an instance based on the uncertainties. The thing is, there are several ways to measure uncertainty. modAL was built to make it really easy for you to plug them into your active learning pipeline. Even your own custom built ones.

# The modAL.uncertainty module
The module contains two type of functions: uncertainty measures and sampling strategies. Uncertainty measures take a classifier and an array of samples as input and they return an array of corresponding uncertainties. Sampling strategies take the same input but they return the samples to be labelled by the Oracle.

## Query strategies

### Uncertainty sampling

```uncertainty_sampling(classifier, X, n_instances=1, **uncertainty_measure_kwargs)```

Uncertainty sampling query strategy. Selects the least sure instances for labelling.

**Parameters**  
*classifier*: sklearn classifier object, for instance sklearn.ensemble.RandomForestClassifier  
    The classifier for which the labels are to be queried.

*X*: numpy.ndarray of shape (n_samples, n_features)  
    The pool of samples to query from.

*n_instances*: int  
    Number of samples to be queried.

*uncertainty_measure_kwargs*: keyword arguments  
    Keyword arguments to be passed for the uncertainty measure function.

**Returns**  
*query_idx*: numpy.ndarray of shape (n_instances, )  
    The indices of the instances from X_pool chosen to be labelled.

*X_pool[query_idx]*: numpy.ndarray of shape (n_instances, n_features)  
    The instances from X_pool chosen to be labelled.

***

### Margin sampling

```margin_sampling(classifier, X, n_instances=1, **uncertainty_measure_kwargs)```

Margin sampling query strategy. Selects the instances where the difference between
the first most likely and second most likely classes are the smallest.

**Parameters**  
*classifier*: sklearn classifier object, for instance sklearn.ensemble.RandomForestClassifier  
    The classifier for which the labels are to be queried.

*X*: numpy.ndarray of shape (n_samples, n_features)  
    The pool of samples to query from.

*n_instances*: int  
    Number of samples to be queried.

*uncertainty_measure_kwargs*: keyword arguments  
    Keyword arguments to be passed for the uncertainty measure function.

**Returns**  
*query_idx*: numpy.ndarray of shape (n_instances, )  
    The indices of the instances from X_pool chosen to be labelled.

*X_pool[query_idx]*: numpy.ndarray of shape (n_instances, n_features)  
    The instances from X_pool chosen to be labelled.

***

### Entropy sampling

```entropy_sampling(classifier, X, n_instances=1, **uncertainty_measure_kwargs)```

Entropy sampling query strategy. Selects the instances where the class probabilities
have the largest entropy.

**Parameters**  
*classifier*: sklearn classifier object, for instance sklearn.ensemble.RandomForestClassifier  
    The classifier for which the labels are to be queried.

*X*: numpy.ndarray of shape (n_samples, n_features)  
    The pool of samples to query from.

*n_instances*: int  
    Number of samples to be queried.

*uncertainty_measure_kwargs*: keyword arguments  
    Keyword arguments to be passed for the uncertainty measure function.

**Returns**  
*query_idx*: numpy.ndarray of shape (n_instances, )  
    The indices of the instances from X_pool chosen to be labelled.

*X_pool[query_idx]*: numpy.ndarray of shape (n_instances, n_features)  
    The instances from X_pool chosen to be labelled.

## Uncertainty measures

### Classifier uncertainty

```classifier_uncertainty(classifier, X, **predict_proba_kwargs)```

Classification uncertainty of the classifier for the provided samples.

**Parameters**  
*classifier*: sklearn classifier object, for instance sklearn.ensemble.RandomForestClassifier  
    The classifier for which the uncertainty is to be measured.

*X*: numpy.ndarray of shape (n_samples, n_features)  
    The samples for which the uncertainty of classification is to be measured.

*predict_proba_kwargs*: keyword arguments  
    Keyword arguments to be passed for the predict_proba method of the classifier.

**Returns**  
*uncertainty*: numpy.ndarray of shape (n_samples, )  
    Classifier uncertainty, which is 1 - P(prediction is correct).

**References**  
\[1\] Settles, Burr: Active Learning, (Morgan & Claypool Publishers), equation no. (2.1)

***

### Classifier margin

```classifier_margin(classifier, X, **predict_proba_kwargs)```

Classification margin uncertainty of the classifier for the provided samples.
This uncertainty measure takes the first and second most likely predictions
and takes the difference of their probabilities, which is the margin.

**Parameters**  
*classifier*: sklearn classifier object, for instance sklearn.ensemble.RandomForestClassifier  
    The classifier for which the uncertainty is to be measured

*X*: numpy.ndarray of shape (n_samples, n_features)  
    The samples for which the uncertainty of classification is to be measured

*predict_proba_kwargs*: keyword arguments  
    Keyword arguments to be passed for the predict_proba method of the classifier

**Returns**  
*margin*: numpy.ndarray of shape (n_samples, )  
    Margin uncertainty, which is the difference of the probabilities of first
    and second most likely predictions.

**References**  
\[1\] Settles, Burr: Active Learning, (Morgan & Claypool Publishers), equation no. (2.2)

***

### Classifier entropy

```classifier_entropy(classifier, X, **predict_proba_kwargs)```  

Entropy of predictions of the for the provided samples.

**Parameters**  
*classifier*: sklearn classifier object, for instance sklearn.ensemble.RandomForestClassifier  
    The classifier for which the prediction entropy is to be measured.

*X*: numpy.ndarray of shape (n_samples, n_features)  
    The samples for which the prediction entropy is to be measured.

*predict_proba_kwargs*: keyword arguments  
    Keyword arguments to be passed for the predict_proba method of the classifier.

**Returns**  
*entr*: numpy.ndarray of shape (n_samples, )  
    Entropy of the class probabilities.

**References**  
\[1\] Settles, Burr: Active Learning, (Morgan & Claypool Publishers), equation no. (2.3)
