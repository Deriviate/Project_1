#%%
import numpy as np
import pandas as pd
import sklearn as sk
import seaborn as sns
from helper import plot_boundary 
from sklearn import tree
from prettytable import PrettyTable
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

pd.set_option('display.width', 100)
pd.set_option('display.max_columns', 20)
plt.rcParams["figure.figsize"] = (12,8)

elect_train = pd.read_csv("election_train.csv")

elect_test = pd.read_csv("election_test.csv")

elect_train.head()

x_train = elect_train[['minority','bachelor']]
x_test = elect_test[['minority','bachelor']]
elect_train['counter'] = elect_train['trump'] > elect_train['clinton']
elect_test['counter'] = elect_test['trump'] > elect_test['clinton']

y_train = elect_train['counter']

y_test = elect_test['counter']

#%%
plt.scatter(elect_train[elect_train["counter"]==1]["minority"], elect_train[elect_train["counter"]==1]["bachelor"],marker=".",color="blue",label="Trump", s=50, alpha=0.4)
plt.scatter(elect_train[elect_train["counter"]==0]["minority"], elect_train[elect_train["counter"]==0]["bachelor"],marker=".",color="green",label="Clinton", s=50, alpha=0.4)
plt.xlabel("minority")
plt.ylabel("bachelor")
plt.legend()
plt.show();

dtree = DecisionTreeClassifier(max_depth=3,criterion='gini')
X_train = elect_train[['minority']]

dtree.fit(X_train,y_train)
#%%
plt.figure(figsize=(30,20))

tree.plot_tree(
                dtree,
                feature_names=['minority'],
                class_names=['trump','clinton'],
                filled=True)
plt.show();

X_train = elect_train[['minority','bachelor']]

X_test = elect_test[['minority','bachelor']]

y_train = elect_train['won']

y_test = elect_test['won']

dt1 = DecisionTreeClassifier(max_depth=2)

dt1.fit(X_train,y_train)

dt2 = DecisionTreeClassifier(max_depth=10)

dt2.fit(X_train,y_train) 
plot_boundary(elect_train, dt1, dt2)
pred_cols = ['minority', 'density','hispanic','obesity','female','income','bachelor','inactivity']

X_train = elect_train[['minority', 'density','hispanic','obesity','female','income','bachelor','inactivity']]
X_test = elect_test[['minority', 'density','hispanic','obesity','female','income','bachelor','inactivity']]


dt1 = DecisionTreeClassifier(max_depth=2)

dt2 = DecisionTreeClassifier(max_depth=10)

dt3 = DecisionTreeClassifier(max_depth=15)

dt1.fit(X_train,y_train)
dt2.fit(X_train,y_train)
dt3.fit(X_train,y_train)

dt1_train_acc = dt1.score(X_train,y_train)
dt1_test_acc = dt1.score(X_test,y_test)

dt2_train_acc = dt2.score(X_train,y_train)
dt2_test_acc = dt2.score(X_test,y_test)

dt3_train_acc = dt3.score(X_train,y_train)
dt3_test_acc = dt3.score(X_test,y_test)
#%%
pt = PrettyTable()
pt.field_names = ['Max Depth', 'Number of Features', 'Train Accuracy', 'Test Accuracy']
pt.add_row([2, len(pred_cols), round(dt1_train_acc, 4), round(dt1_test_acc,4)])
pt.add_row([10, len(pred_cols), round(dt2_train_acc,4), round(dt2_test_acc,4)])
pt.add_row([15, len(pred_cols), round(dt3_train_acc,4), round(dt3_test_acc,4)])
print(pt)

# %%
