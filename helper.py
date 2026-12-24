"""Plot the decision boundaries of two trees side by side."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_boundary(elect_train, dt1, dt2 ):
    y_train = elect_train['won']
    x1_min, x1_max = elect_train['minority'].min() - 1, elect_train['minority'].max() + 1
    x2_min, x2_max = elect_train['bachelor'].min() - 1, elect_train['bachelor'].max() + 1
    x1x, x2x = np.meshgrid(np.linspace(x1_min, x1_max, 400),
                         np.linspace(x2_min, x2_max, 400))

    grid = pd.DataFrame({"minority": x1x.ravel(), "bachelor": x2x.ravel()})
    yhat2 = dt1.predict(grid).reshape(x1x.shape)
    yhat10 = dt2.predict(grid).reshape(x1x.shape)


    fig, (ax1,ax2) = plt.subplots(1,2, figsize=[15,6])

    ax1.contourf(x1x, x2x, yhat2, alpha=0.2,cmap="PiYG");
    ax1.scatter(elect_train['minority'][y_train==1], elect_train['bachelor'][y_train==1],marker=".",color="green",label="Trump")
    ax1.scatter(elect_train['minority'][y_train==0], elect_train['bachelor'][y_train==0],marker=".",color="purple",label="Clinton")

    ax1.set_xlabel("minority")
    ax1.set_ylabel("bachelor")
    ax1.set_title("Decision Tree with max_depth=2")
    ax1.legend()

    ax2.contourf(x1x, x2x, yhat10, alpha=0.2,cmap="PiYG");
    ax2.scatter(elect_train['minority'][y_train==1], elect_train['bachelor'][y_train==1],marker=".",color="green",label="Trump")
    ax2.scatter(elect_train['minority'][y_train==0], elect_train['bachelor'][y_train==0],marker=".",color="purple",label="Clinton")

    ax2.set_xlabel("minority")
    ax2.set_ylabel("bachelor")
    ax2.set_title("Decision Tree with max_depth=10")
    ax2.legend()
