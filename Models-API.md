# The modAL.models module
Currently, modAL supports two popular active learning models: *uncertainty based sampling* and *query by committee*. The classical uncertainty based models with one classifier are implemented in the ActiveLearner class, while with the Committee class you can use several scikit-learn estimators in an ensemble model.

## Page contents

[ActiveLearner](#ActiveLearner)
* [ActiveLearner.fit(X, y)](#ActiveLearner.fit)  
* [ActiveLearner.predict(X)](#ActiveLearner.predict)  
* [ActiveLearner.predict_proba(X)](#ActiveLearner.predict_proba)  
* [ActiveLearner.query(X)](#ActiveLearner.query)  
* [ActiveLearner.score(X, y)](#ActiveLearner.score)  
* [ActiveLearner.teach(X, y)](#ActiveLearner.teach)

[Committee](#Committee)
* [Committee.predict(X)](#Committee.predict)  
* [Committee.predict_proba(X)](#Committee.predict_proba)  
* [Committee.query(X)](#Committee.query)  
* [Committee.teach(X, y)](#Committee.teach)  
* [Committee.vote(X)](#Committee.vote)  
* [Committee.vote_proba(X)](#Committee.vote_proba)

# ActiveLearner<a name="ActiveLearner"></a>
This class is an abstract model of a general active learning algorithm.

**Parameters**  
*predictor*: scikit-learn estimator  
    The estimator to be used in the active learning loop.

*query_strategy*: function  
    Function providing the query strategy for the active learning
    loop, for instance modAL.uncertainty.uncertainty_sampling.

*training_samples*: None or numpy.ndarray of shape (n_samples, n_features)  
    Initial training samples, if available.

*training_labels*: None or numpy.ndarray of shape (n_samples, )  
    Initial training labels corresponding to initial training samples

*fit_kwargs*: keyword arguments for the fit method

**Attributes**  
*predictor*: scikit-learn estimator  
    The estimator to be used in the active learning loop.

*uncertainty_measure*: function  
    Function providing the uncertainty measure, for instance
    modAL.uncertainty.classifier_uncertainty.

*query_strategy*: function  
    Function providing the query strategy for the active learning
    loop, for instance modAL.query.max_uncertainty.

*_training_samples*: None numpy.ndarray of shape (n_samples, n_features)  
    If the model hasn't been fitted yet: None  
    If the model has been fitted already: numpy.ndarray containing the
    samples which the model has been trained on

*_training_labels*: None or numpy.ndarray of shape (n_samples, )  
    If the model hasn't been fitted yet: None  
    If the model has been fitted already: numpy.ndarray containing the
    labels corresponding to _training_samples

**Examples**  
```python
>>> import numpy as np
>>> from sklearn.datasets import load_iris
>>> from sklearn.ensemble import RandomForestClassifier
>>> from modAL.models import ActiveLearner
>>>
>>> iris = load_iris()
>>> # give initial training examples
>>> X_training = iris['data'][[0, 50, 100]]
>>> y_training = iris['target'][[0, 50, 100]]
>>>
>>> # initialize active learner
>>> learner = ActiveLearner(
...     predictor=RandomForestClassifier(),
...     X_initial=X_training, y_initial=y_training
... )
>>>
>>> # querying for labels
>>> query_idx, query_sample = learner.query(iris['data'])
>>>
>>> # ...obtaining new labels from the Oracle...
>>>
>>> # teaching newly labelled examples
>>> learner.teach(
...     X=iris['data'][query_idx].reshape(1, -1),
...     y=iris['target'][query_idx].reshape(1, )
... )
```

## .fit(X, y)<a name="ActiveLearner.fit"></a>
Interface for the fit method of the predictor. Fits the predictor
to the supplied data, then stores it internally for the active
learning loop.

**Parameters**  
*X*: numpy.ndarray of shape (n_samples, n_features)  
    The samples to be fitted.

*y*: numpy.ndarray of shape (n_samples, )  
    The corresponding labels.

*fit_kwargs*: keyword arguments  
    Keyword arguments to be passed to the fit method of the predictor.

**DANGER ZONE**  
When using scikit-learn estimators, calling this method will make the
ActiveLearner forget all training data it has seen!

## .predict(X)<a name="ActiveLearner.predict"></a>
Estimator predictions for X. Interface with the predict
method of the estimator.

**Parameters**  
*X*: numpy.ndarray of shape (n_samples, n_features)  
    The samples to be predicted.

*predict_kwargs*: keyword arguments  
    Keyword arguments to be passed to the predict method of the classifier.

**Returns**  
*pred*: numpy.ndarray of shape (n_samples, )  
    Estimator predictions for X.

## .predict_proba(X)<a name="ActiveLearner.predict_proba"></a>
Class probabilities if the predictor is a classifier.
Interface with the predict_proba method of the classifier.

**Parameters**  
*X*: numpy.ndarray of shape (n_samples, n_features)  
    The samples for which the class probabilities are to be predicted.

*predict_proba_kwargs*: keyword arguments  
    Keyword arguments to be passed to the predict_proba method of the
    classifier.

**Returns**  
*proba*: numpy.ndarray of shape (n_samples, n_classes)  
    Class probabilities for X.

## .query(X)<a name="ActiveLearner.query"></a>
Finds the n_instances most informative point in the data provided by calling
the query_strategy function. Returns the queried instances and its indices.

**Parameters**  
*X*: numpy.ndarray of shape (n_samples, n_features)  
    The pool of samples from which the query strategy should choose
    instances to request labels.

*query_kwargs*: keyword arguments  
    Keyword arguments for the uncertainty measure function

**Returns**  
*query_idx*: numpy.ndarray of shape (n_instances, )  
    The indices of the instances from X_pool chosen to be labelled.

*X[query_idx]*: numpy.ndarray of shape (n_instances, n_features)  
    The instances from X_pool chosen to be labelled.

## .score(X, y)<a name="ActiveLearner.score"></a>
Interface for the score method of the predictor.

**Parameters**  
*X*: numpy.ndarray of shape (n_samples, n_features)  
    The samples for which prediction accuracy is to be calculated

*y*: numpy.ndarray of shape (n_samples, )  
    Ground truth labels for X

*score_kwargs*: keyword arguments  
    Keyword arguments to be passed to the .score() method of the
    classifier

**Returns**  
*mean_accuracy*: numpy.float containing the mean accuracy of the predictor

## .teach(X, y)<a name="ActiveLearner.teach"></a>
Adds X and y to the known training data and retrains the predictor
with the augmented dataset.

**Parameters**  
*X*: numpy.ndarray of shape (n_samples, n_features)  
    The new samples for which the labels are supplied by the expert.

*y*: numpy.ndarray of shape (n_samples, )  
    Labels corresponding to the new instances in X.

*fit_kwargs*: keyword arguments  
    Keyword arguments to be passed to the fit method
    of the predictor.

# Committee<a name="Committee"></a>
This class is an abstract model of a committee-based active learning algorithm.

**Parameters**  
*learner_list*: list  
    A list of ActiveLearners forming the Committee.

*query_strategy*: function  
    Query strategy function. Committee supports disagreement-based query strategies
    from modAL.disagreement, but uncertainty-based strategies from modAL.uncertainty
    are also supported.

**Attributes**  
*classes_*: numpy.ndarray of shape (n_classes, )  
    Class labels known by the Committee.

*n_classes_*: int  
    Number of classes known by the Committee

**Examples**
```python
>>> import numpy as np
>>> from sklearn.datasets import load_iris
>>> from sklearn.neighbors import KNeighborsClassifier
>>> from sklearn.ensemble import RandomForestClassifier
>>> from modAL.models import ActiveLearner, Committee
>>>
>>> iris = load_iris()
>>>
>>> # initialize ActiveLearners
>>> learner_1 = ActiveLearner(
...     predictor=RandomForestClassifier(),
...     X_initial=iris['data'][[0, 50, 100]], y_initial=iris['target'][[0, 50, 100]]
... )
>>> learner_2 = ActiveLearner(
...     predictor=KNeighborsClassifier(n_neighbors=3),
...     X_initial=iris['data'][[1, 51, 101]], y_initial=iris['target'][[1, 51, 101]]
... )
>>>
>>> # initialize the Committee
>>> committee = Committee(
...     learner_list=[learner_1, learner_2]
... )
>>>
>>> # querying for labels
>>> query_idx, query_sample = committee.query(iris['data'])
>>>
>>> # ...obtaining new labels from the Oracle...
>>>
>>> # teaching newly labelled examples
>>> committee.teach(
...     X=iris['data'][query_idx].reshape(1, -1),
...     y=iris['target'][query_idx].reshape(1, )
... )
```

## .predict(X)<a name="Committee.predict"></a>
Predicts the class of the samples by picking the consensus prediction.

**Parameters**  
*X*: numpy.ndarray of shape (n_samples, n_features)  
    The samples to be predicted.

*predict_proba_kwargs*: keyword arguments  
    Keyword arguments to be passed to the predict_proba method of the
    Committee.

**Returns**  
*prediction*: numpy.ndarray of shape (n_samples, )  
    The predicted class labels for X.

## .predict_proba(X)<a name="Committee.predict_proba"></a>
Consensus probabilities of the Committee.

**Parameters**  
*X*: numpy.ndarray of shape (n_samples, n_features)  
    The samples for which the class probabilities are
    to be predicted.

*predict_proba_kwargs*: keyword arguments  
    Keyword arguments to be passed to the predict_proba method of the
    Committee.

**Returns**  
*proba*: numpy.ndarray of shape (n_samples, n_classes)  
    Class probabilities for X.

## .query(X)<a name="Committee.query"></a>
Finds the n_instances most informative point in the data provided by calling
the query_strategy function. Returns the queried instances and its indices.

**Parameters**  
*X*: numpy.ndarray of shape (n_samples, n_features)  
    The pool of samples from which the query strategy should choose
    instances to request labels.

*query_kwargs*: keyword arguments  
    Keyword arguments for the uncertainty measure function

**Returns**  
*query_idx*: numpy.ndarray of shape (n_instances, )  
    The indices of the instances from X_pool chosen to be labelled.

*X[query_idx]*: numpy.ndarray of shape (n_instances, n_features)  
    The instances from X_pool chosen to be labelled.

## .teach(X, y)<a name="Committee.teach"></a>
Adds X and y to the known training data for each learner
and retrains the Committee with the augmented dataset.

**Parameters**  
*X*: numpy.ndarray of shape (n_samples, n_features)  
    The new samples for which the labels are supplied
    by the expert.

*y*: numpy.ndarray of shape (n_samples, )  
    Labels corresponding to the new instances in X.

*fit_kwargs*: keyword arguments  
    Keyword arguments to be passed to the fit method
    of the predictor.

## .vote(X)<a name="Committee.vote"></a>
Predicts the labels for the supplied data for each learner in
the Committee.

**Parameters**  
*X*: numpy.ndarray of shape (n_samples, n_features)  
    The samples to cast votes.

*predict_kwargs*: keyword arguments  
    Keyword arguments to be passed for the learners .predict() method.

**Returns**  
*vote*: numpy.ndarray of shape (n_samples, n_learners)  
    The predicted class probability for each learner in the Committee
    and each sample in X.

## .vote_proba(X)<a name="Committee.vote_proba"></a>
Predicts the probabilities of the classes for each sample and each learner.

**Parameters**  
*X*: numpy.ndarray of shape (n_samples, n_features)  
    The samples for which class probabilities are to be calculated.

*predict_proba_kwargs*: keyword arguments  
    Keyword arguments for the .predict_proba() method of the learners.

**Returns**  
*vote_proba*: numpy.ndarray of shape (n_samples, n_learners, n_classes)  
    Probabilities of each class for each learner and each instance.
