# Using uncertainty sampling
When you present unlabelled examples to an active learner, it finds you the most *useful* example and presents it for you to be labelled. This is done by first calculating the uncertainty of prediction for each example and select an instance based on the uncertainties. The thing is, there are several ways to measure uncertainty. modAL was built to make it really easy for you to plug them into your active learning pipeline. Even your own custom built ones.

