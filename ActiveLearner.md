# The ActiveLearner class
In modAL, the base active learning model is the ActiveLearner class. In this short tutorial, we are going to see how to use it and what are its basic functionalities.

## Initialization
To create an ActiveLearner object, you need to provide three things: a *scikit-learn estimator object*, an *uncertainty measure function* and a *query strategy function*. Regarding the latter two, you can find built-ins in ```modAL.uncertainty``` and ```modAL.query```, but you can also implement your own. For instance, you can just simply do the following.
```python
from modAL.models import ActiveLearner
from modAL.uncertainty import max_margin
from modAL.query import max_uncertainty
from sklearn.ensemble import RandomForestClassifier()

learner = ActiveLearner(
    predictor=RandomForestClassifier(),
    uncertainty_measure=max_margin,
    query_strategy=max_uncertainty
)
```
If you have initial training data available, you can train the predictor by passing it via the arguments ```X_initial``` and ```y_initial```. For instance, if the samples are contained in ```X_training``` and the labels are in ```y_training```, you can do the following.
```python
learner = ActiveLearner(
    predictor=RandomForestClassifier(),
    uncertainty_measure=max_margin,
    query_strategy=max_uncertainty
    X_initial=X_training, y_initial=y_training
)
```
After initialization, your ActiveLearner is ready to ask and learn! The learner keeps track of the training data it has seen during its lifetime.

## Training
To teach newly acquired labels for the ActiveLearner, you should use the ```.teach(X, y)``` method. This augments the available training data with the new samples ```X``` and new labels ```y``` and refits the predictor to this augmented training dataset. Just like this:
```python
learner.teach(X, y)
```
If you would like to start from scratch, you can use the ```.fit(X, y)``` method to make the learner forget everything it has seen and fit the model to the newly provided data.

## Querying for labels
Active learners are called *active* because if you provide them unlabelled samples, they can select you the best instances to label. In modAL, you can achieve this by calling the ```.query(X)``` method:
```python
query_idx, query_sample = learner.query(X)

# ...
# requesting label from oracle
# ...

learner.teach(query_sample, query_label)
```

## Prediction and scoring
To use the ActiveLearner for prediction and to calculate the mean accuracy score, you can just do what you would do with a *scikit-learn* classifier: call the ```.predict(X)``` and ```.score(X, y)``` methods. If you would like to use more sophisticated metrics for your prediction, feel free to use a function from ```sklearn.metrics```, which is compatible with modAL.