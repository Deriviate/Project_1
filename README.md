# 2016 US Election: County-Level Prediction

Decision trees (scikit-learn) that predict whether Trump or Clinton won each county,
from demographic data. 2,620 counties for training, 492 for testing.

## Results

| Model | Test accuracy |
|---|---|
| Baseline: always answer "Trump" | 85.8% |
| Decision tree, depth 10 (chosen by 5-fold cross-validation) | 91.3% |

Most counties went to Trump, so the baseline is already high. The model is about 5 points better.

![Decision boundaries](figures/decision_boundaries.png)

![Top levels of the chosen tree](figures/tree.png)

## Run it

```bash
pip install -r requirements.txt
python election.py      # prints the results and writes figures/
pip install pytest && pytest
```

## Method

- Missing values are filled with the training medians, so nothing leaks from the test set.
- Tree depth is chosen by cross-validation on the training data only.
