import numpy as np
from itertools import product
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from modAL.models import ActiveLearner, Committee
from modAL.disagreement import vote_entropy, consensus_entropy, KL_max_disagreement

# creating the dataset
im_width = 500
im_height = 500
data = np.zeros((im_height, im_width))
# each disk is coded as a triple (x, y, r), where x and y are the centers and r is the radius
disks = [(150, 150, 80), (360, 300, 100)]
for i, j in product(range(im_width), range(im_height)):
    for x, y, r in disks:
        if (x-i)**2 + (y-j)**2 < r**2:
            data[i, j] = 1

# visualizing the dataset
with plt.style.context('seaborn-white'):
    plt.figure(figsize=(10, 10))
    plt.imshow(data)
    plt.title('The shapes to learn')
    plt.savefig('dis-data.png')
    plt.show()

# create the pool from the image
X_pool = np.transpose(
    [np.tile(np.asarray(range(data.shape[0])), data.shape[1]),
     np.repeat(np.asarray(range(data.shape[1])), data.shape[0])]
)
# map the intensity values against the grid
y_pool = np.asarray([data[P[0], P[1]] for P in X_pool])

initial_idx_1 = [0, 499, 499*im_width, 499+499*im_width, 150+150*im_width, 140+140*im_width, 160+160*im_width]
initial_idx_1 = initial_idx_1 + list(np.random.choice(range(len(X_pool)), size=20, replace=False))

initial_idx_2 = [0, 499, 499*im_width, 499+499*im_width, 360+300*im_width, 370+290*im_width, 350+310*im_width]
initial_idx_2 = initial_idx_2 + list(np.random.choice(range(len(X_pool)), size=20, replace=False))

learner_1 = ActiveLearner(
    predictor=RandomForestClassifier(),
    X_initial=X_pool[initial_idx_1], y_initial=y_pool[initial_idx_1]
)

learner_2 = ActiveLearner(
    predictor=RandomForestClassifier(),
    X_initial=X_pool[initial_idx_2], y_initial=y_pool[initial_idx_2]
)

n_learners = 2
committee = Committee([learner_1, learner_2])

# visualizing every learner in the Committee
with plt.style.context('seaborn-white'):
    plt.figure(figsize=(7*n_learners, 7))
    for learner_idx, learner in enumerate(committee):
        plt.subplot(1, n_learners, learner_idx+1)
        plt.imshow(learner.predict(X_pool).reshape(im_height, im_width))
        plt.title('Learner no. %d' % (learner_idx + 1))
    plt.savefig('dis-learners.png')
    plt.show()

# visualizing consensus prediction
with plt.style.context('seaborn-white'):
    plt.figure(figsize=(7*n_learners, 7))
    plt.imshow(committee.predict(X_pool).reshape(im_height, im_width))
    plt.title('Consensus prediction')
    plt.savefig('dis-consensus.png')
    plt.show()

funcs = [(vote_entropy, "Vote entropy"),
         (consensus_entropy, "Consensus entropy"),
         (KL_max_disagreement, "Max disagreement")]

# visualizing disagreement measures
with plt.style.context('seaborn-white'):
    plt.figure(figsize=(10*len(funcs), 10))
    for idx, (disagr, disagr_name) in enumerate(funcs):
        plt.subplot(1, 3, idx + 1)
        plt.imshow(disagr(committee, X_pool).reshape(im_height, im_width))
        plt.title(disagr_name)
    plt.savefig('dis-measures.png')
    plt.show()
