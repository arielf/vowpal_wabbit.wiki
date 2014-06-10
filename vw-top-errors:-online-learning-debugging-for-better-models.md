### Introduction

`vw-top-errors` is a utility designed to help you in your quest for better models.

Many causes can lead to bad models. Among them:

* A bad choice of features (e.g. including a noisy, irrelevant feature in the train-set)
* Bad feature engineering (feature encoding) - a bug in the process extracting the features
* Pathological examples (with outlier features, or other erroneous values)
* Incorrectly labeled examples

The central idea of `vw-top-errors` is to help you quickly pin-point any of the above.

### Usage:

To use `vw-top-errors` simply prepend it to your training-command.  Example:

```
    vw-top-errors vw [vw-options] trainset-file
```

`vw-top-errors` runs two training passes:

The 1st pass, look at deviations in loss convergence.  Examples which are making the loss jump in unexpected ways, will be recorded.

In the 2nd pass, `vw-top-errors` audits the learning process with `-a` to single out the notable features in the deviant examples.

### Example
Here's an example of running `vw-top-errors` invocation and output on a stock-market (ETF) dataset.
The `4` and `3` arguments are optional.  `4` is the number of examples (top N deviant examples) we want to look into, and `3` is the number of top features in these top examples.

```
$ vw-top-errors 4 3 vw --loss_function quantile -d f5-252.tt.gz
=== Top-4 (highest loss) diverging examples:
Example Loss
17      0.172859
31554   0.129703
21      0.119024
16450   0.115047

=== Top-weighting underlying 3 features @ diverging examples:
Example #17: 0.114812 GLD/20130531
        Feature Weight          Full-audit-data
        f^t40   3.669180        f^t40:99972:-0.0117766:3.66918@0.000447611
        f^t5    0.976870        f^t5:171419:0.0146832:0.97687@0.00135134
        f^t20   0.816304        f^t20:118619:-0.0169199:0.816304@0.000558063
Example #21: 0.218999 DOG/20130531
        Feature Weight          Full-audit-data
        f^t40   2.011000        f^t40:99972:-0.00864691:2.011@0.000501912
        f^t5    1.836010        f^t5:171419:0.000550335:1.83601@0.00178687
        f^t1    -1.830390       f^t1:90905:0.000347283:-1.83039@0.000568587
Example #16450: 0.550826 INDL/20130821
        Feature Weight          Full-audit-data
        f^t40   -3.447140       f^t40:99972:-0.0313134:-3.44714@0.6858
        Constant        0.516330        Constant:116060:1:0.51633@4112.25
        f^t10   -0.483964       f^t10:218947:-0.152575:-0.483964@2.41574
Example #31554: 0.544022 INDL/20131105
        Feature Weight          Full-audit-data
        f^t40   -4.948500       f^t40:99972:0.0257327:-4.9485@1.02933
        f^t20   -1.321280       f^t20:118619:0.0135414:-1.32128@2.3628
        Constant        0.497899        Constant:116060:1:0.497899@7888.25

=== Top adverse features (in descending mean weight)
Name                    Mean-Weight  Examples
f^t40                   3.518955    17 21 16450 31554
f^t1                    1.830390    21
f^t5                    1.406440    21 17
f^t20                   1.068792    17 31554
Constant                0.507114    16450 31554
f^t10                   0.483964    16450
```

### Interpreting the results

Generally, the biggest jumps in error happen at the beginning of training (examples number 17 and 21 above).  This is because the model has not yet learned enough.  These should be discounted.

Examples 16450 and 31554 are very different.  They come late in the process, and make the loss jump in unusual ways.  Looking deeper into these examples, hints further at the reason.  INDL is an India ETF which is very volatile.  Either we have bad data on a couple of days  2013-08-21 and 2013-11-05, or there was some news which made the ETF move in very unusual ways in these days.  This is exactly what `vw-top-error` was designed for.  We now know what to look into.  If the data is bad, we can fix it.  If the moves are genuine, we can try further to understand why.
