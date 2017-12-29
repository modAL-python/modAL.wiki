# Extending modAL
modAL was designed for researchers, allowing quick and efficient prototyping. For this purpose, modAL makes it easy for you to use your customly designed parts, for instance query strategies or new classifier algorithms.

## Page contents
[Writing your own query strategy](#query-strategy)  
[Using your custom classifiers](#custom-classifiers)

## Writing your own query strategy<a name="query-strategy"></a>
In modAL, a query strategy for active learning is implemented as a function, taking an estimator with a bunch of data and turning it into a data point from the data you supplied to it. Exactly like in the following.
```python
def some_query_strategy(classifier, X, a_keyword_argument=42):
    proba = classifier.predict_proba(X)
    # ...
    # ... do some magic and find the most informative instance ...
    # ...
    return query_idx, X[query_idx]
```
Putting this to work is as simple as the following.
```python
from modAL.models import ActiveLearner
from sklearn.ensemble import RandomForestClassifier

# initializing the learner
learner = ActiveLearner(
    predictor=RandomForestClassifier(),
	query_strategy=some_query_strategy
)

# querying for labels
query_idx, query_instance = learner.query(X)
```
For a more elaborate example see for instance this example of [active regression](Active-regression.md).

## Using your custom classifiers<a name="custom-classifiers"></a>
As long as your classifier follows 
