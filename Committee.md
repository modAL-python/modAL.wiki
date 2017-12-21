# The Committee class

One of the popular active learning strategies is the *Query by Committee*, where we keep several hypotheses (i.e. trained classifiers) about the data, and we select our queries by measuring the disagreement of the hypotheses. In modAL, this model is implemented in the Committee class.

## Page contents
[Initialization](#initialization)  
[Iterating through the learners of the Committee](#iterating)
[Training and querying for labels](#training-querying)  
[Query strategies](#query-strategies)  
[Voting and predicting](#voting-predicting)

## Initialization<a name="initialization"></a>
To create a Committee object, you need to provide two things: a list of *ActiveLearner* objects and a *query strategy function*. (A list of *scikit-learn estimators* won't suffice, because each learner needs to keep track of the training examples it has seen.) For instance, you can do the following.
```python
from modAL.models import Committee
from modAL.disagreement import vote_entropy_sampling

# a list of ActiveLearners:
learners = [learner_1, learner_2]

committee = Committee(
    learner_list=learners,
    query_strategy=vote_entropy_sampling
)
```
You can find the disagreement-based query strategies in ```modAL.disagreement```, although a Committee works with uncertainty sampling strategies also. (Using a Committee with uncertainty sampling can be useful, for instance if you would like to build an active regression model and you need an ensemble of regressors to estimate uncertainty.)

## Iterating through the learners of the Committee<a name="iterating"></a>

## Training and querying for labels<a name="training-querying"></a>
Training and querying for labels work exactly the same as for the ActiveLearner. To teach new examples for the Committee, you should use the ```.teach(X, y)``` method, where ```X``` contains the new training examples and ```y``` contains the corresponding labels or values. This teaches the new training example for all learners in the Committee, hopefully improving performance.

To select the best instances to label, use the ```.query(X)``` method, just like for the ActiveLearner. It simply calls the query strategy function you specified, which measures the utility for each sample and selects the ones having the highest utility.

## Query strategies<a name="query-strategies"></a>
Currently, there are three built-in query by committee strategies in modAL: *max vote entropy*, *max uncertainty entropy* and *max disagreement*. They are located in the ```modAL.disagreement``` module. You can find an [informal tutorial here](Disagreement-sampling). For technical details, see the [API reference for disagreement sampling](Disagreement-sampling-API).

## Voting and predicting<a name="voting-predicting"></a>
Although the API for predicting is the same for Committee than the ActiveLearner class, they are working slightly differently under the hood.

To obtain the predictions and class probabilities *for each learner* in the Committee, you should use the ```.vote(X)``` and ```.vote_proba(X)``` methods, where ```X``` contains the samples to be predicted.  
```.vote(X)``` returns a numpy array of shape \[n_samples, n_learners\] containing the class predictions according to each learner, while ```.vote_proba(X)``` returns a numpy array of shape \[n_samples, n_learners, n_classes\] containing the class probabilities for each learner. You don't need to worry about different learners seeing a different set of class labels, Committee is smart about that.

To get the predictions and class probabilities of the Committee itself, you shall use the ```.predict(X)``` and ```.predict_proba()``` methods, they are used like their ```scikit-learn``` relatives. ```.predict_proba()``` returns the class probability averaged across each learner (the so-called *consensus probabilities*), while ```.predict()``` selects the most likely label based on the consensus probabilities.
