*By:* _Ariel Faigon_

### Introduction

`vw-top-errors` is a utility included with **vowpal wabbit** (`utl/vw-top-errors` in the source tree).
Its purpose is to help you **design better models**.

`vw-top-errors` "debugs" the online learning process by pointing out **unusual deviations from model convergence**.  In the author's experience, generalization errors (bad performance on unseen data) don't normally spring out of the blue. Often there are hints of problems and imperfections, albeit small, in earlier training.  These little imperfections might later manifest in larger numbers and magnitude after models are deployed, so catching them early can help steer you in the right direction.

Many causes may lead to bad models.  Among them:

* Bad feature selection (e.g. including noisy irrelevant features in the train-set)
* Bad feature engineering (feature encoding); a flaw in the process extracting or generating the features from initial data
* Pathological examples: outlier-valued features; other random erroneous values
* Incorrectly labeled examples

The central idea of `vw-top-errors` is to help you to **quickly pinpoint any of the above**.  IOW: `vw-top-errors`  shines a light on those examples and features that are most adverse to model convergence during online training and which may become even more problematic after model deployment.  In short, `vw-top-errors` is an "online training anomaly detector" (Thanks Ben!)

### An extreme "something has gone wrong" demonstration

Here's an extreme example of online-learning gone wrong. This is a spam/ham binary classification data-set.  The blue line shows progressive mean-loss over a learning sequence where `--power_t 0.9` was used.  Obviously `--power_t` was ratcheted up too much (from the default `0.5` to `0.9`). As a result, learning was heavily biased towards discounting old examples, and over-weighting new ones. At some point during learning, a "bad example" was encountered, which made a mostly good (and strong), so far, feature, _**invert its sign**_ and cause the learning process to proceed in reverse direction: un-learning, if you will.

![convergence vs divergence with high --power_t](http://i.imgur.com/XqsABQ2.png?1)

Looking at such a sequence with `vw-top-errors` has pointed to the exact feature and example number where learning started going haywire allowing the user to realize the problem and fix the issue.   The user removed the too high `--power_t` and switched back to default (this is a general lesson: don't change `vw` defaults unless you're really sure about what you're doing).  The result was the red-line showing good loss convergence with no surprises.  In addition, the user noticed that the feature which threw the learning off-course was a `<font face="Verdana" ...>` HTML tag presence in the email.  The user considered this fact and has decided to remove this too generic and common HTML tag (A noisy feature appearing both in spams and hams) from modeling.  Both of these actions helped induce smoother convergence, less unexpected surprises, and better generalization error after model deployment.

### Usage:

To use `vw-top-errors` simply prepend `vw-top-errors` to your `vw` training command.  For example:

```
    vw-top-errors  vw [vw-options...] training-set-file
```

`vw-top-errors` runs two training passes:

The 1st pass looks at the largest *N* deviations in loss convergence.  Those top *N* examples which make the loss jump in unexpected ways, will be recorded.

In the 2nd pass, `vw-top-errors` audits the learning process with `-a` (audit) to single out the notable features in the deviant examples it captured in the 1st pass.

Calling `vw-top-errors` without any arguments, prints a detailed usage message.

```
$ vw-top-errors
Expecting a 'vw' argument followed by training-args
Usage: vw-top-errors [options] [args] vw <vw-training-arguments>...

    Will run 2 passes:
    1) Learning with --progress 1: catch the biggest errors
    2) Learning with --audit: intercept the biggest errors
       and print their highest weights.

    vw-top-errors options (must precede the 'vw' and its args):
        -s      Use sum-of-weights instead of mean-of-weights
                in 'top adverse features' summary
        -v      verbose

    vw-top-errors args (must precede the 'vw' and its args):
        <TopN>          Integer: how many (top error) examples to print
                        (Default: 5)
        <TopWeights>    Integer: how many top weights to print for each
                        (top error) example
                        (Default: 10)
```

### Full run example, with output

Here's an example of running `vw-top-errors` on a stock-market (ETF) dataset file called `f5-252-tt.gz`.  This data-set has over 70,000 examples spanning about 300 ETFs over the course of about 1 year.  You may find a similar, older and less clean data-set in the `vw` source tree at: `test/train-sets/0002.dat`

The `4` and `3` arguments are optional.  `4` is the number of examples (top N deviant examples) we want to look into, and `3` is the number of top-weighted features in these top examples which we would like to inspect.  They are used here for the sake of output brevity.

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

Generally, the biggest jumps in error happen close to the beginning of training (examples number 17 and 21 above).  This is because the model has not yet learned enough.  This particular data-set has over 70,000 examples so very early deviations should be discounted.

Examples `16450` and `31554` are very different.  They come late in the process, and make the loss jump in unusual ways.  Looking deeper into these examples, hints further at the reason.  *INDL* is an India ETF which is unusually volatile due to its 3x leverage.  It is possible that we have some bad data about *INDL* for a couple of dates (`2013-08-21` and `2013-11-05`), or there was some news related to the India stock market which made the *INDL* ETF move in unusual/extreme ways in these particular dates.

This is exactly what `vw-top-errors` was designed for.  We now know what to look into.  If the data is bad, we can fix it.  If the moves are genuine, we can try further to understand why.

As an example, after inspection we may decide to stop including 3x-leveraged ETFs in the data-set, because of their unusual adverse effect on modeling.

Whatever we decide to do, `vw-top-errors` helped us gain a quick insight into the causes of unusual "bumps" in the online learning process.

### Key take-aways

* Debugging data (and models) is considered generally hard
* Many types of models, especially those with a very large number of input features tend to be opaque with little human-level explanatory basis
* There's a dearth of literature on the practice of how to "debug data", and by extension how to create better models
* Outside of the very generic "data visualization" approach, there are no ML "debuggers" I'm aware of, or standard tools to look at model quality beyond end-performance results
* Machine learning practitioners tend to focus on the end results (AUC, Accuracy, Precision, Recall, F2 measure, Test loss) rather than on issues in the *process of learning*
* Machine learning practitioners use a lot of trial-and-error -- to see how it affects the end result -- as opposed to a focused approach to debugging data by finding the core causes of model imperfection
* Generalization error is generally viewed as a fait-accompli, and models are usually viewed as imperfect (which is true) but this leads to a defeatist as-is acceptance of models even though they can be easily further improved.
* Online learning presents a unique opportunity to probe deep into the learning process instance by instance to gain insight into the imperfections that are inherent in the model
* Generalization errors rarely appear out of the blue. Often they are preceded by somewhat or partly simliar "bad examples" in the training set.
* These "bad examples" appear as bumps (slight disagreements with the current model) on the training loss convergence chart.
* `vw-top-errors` can help debug data and improve models by pin-pointing bumps and imperfections in the training process, as well as pointing at the features which cause them.  These features may be good and genuine (lone dissenters that should, nevertheless, be considered) or they might happen to be bona-fide bugs in feature selection, encoding, or the data itself.
