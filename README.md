# Housing-Market-Regression-Predictive-Model
# Introduction #

The regression predictive model presented in this repository is an altered version of an example I conducted during a data science short course. This example seeks to use a decision tree to aid in identifying which predictors have the greatest influence on the price of a home in the Melbourne housing market.

This investigation can be framed around three questions: 
1.	To what extent can physical property characteristics predict residential property prices in Melbourne? 
2.	How much does incorporating geographic information improve predictive performance? 
3.	How does decision tree optimisation affect predictive performance? 

The data for this example was extracted from Kaggle. The web page specifies that this data is used under the specified CC BY-NC-SA 4.0 license. Its use in this activity is solely for academic purposes, and no commercial gain has been derived from its use. 

# Discussion
## Pre-Treatment

The data used for this investigation has 34 857  listed observations and 21 columns. An initial review of the features determined that “*Rooms*”, “*Bathroom*”, “*Car*”, “*Landsize*” and “YearBuilt” were an appropriate starting number of features to aid in predicting housing value. These features relate to the house’s physical characteristics. The second notebook sought to include additional features that sought to determine the extent to which a home’s geography will affect its predicted value. These include “*Distance*”, “*Regionname*”, “*Lattiude*”, “*Longtitude*”. 

In attempting to clean the dataset, one row of duplicate values was identified. Several predictors presented missing values. These were: 
|  Feature | Number of missing rows |
| :--- | :--- |
| Bathroom | 8226|
| Car | 8728|
| Landsize | 11810|
| YearBuilt | 19306|
| Price | 7610|
| Regionname | 3|
| Lattitude | 7976|
| Longtitude | 7976|
| Price | 7610|

Both the duplicates and missing values were removed from the dataset. That took the size of the dataset from 34 857 observations to 10 467 observations for the first notebook and 10 459 for the second notebook. Approximately 30% has been retained. 
The data used for the model was split into training and testing data using the conventional 75-25 ratio. 

## Tree Development
The DecisionTreeRegressor imported from sklearn.tree was used in this example.
# Results Analysis
## Notebook 1.0

Three metrics were selected to measure the model’s predictive performance: R<sup>2</sup>, mean absolute error and root mean squared error. The model’s performance before pruning was as follows

|  Metric | Value |
| :--- | :--- |
| Training R<sup>2</sup> | 0.9906 |
| Testing R<sup>2</sup>| 0.0803 | 
| Mean absolute error| $402 574.63 (AUD) | 
| Root mean squared error| $648 828.75 (AUD) | 

When the tree was visualised, it showed that the first predictor used at the root of the tree was rooms. The tree separated homes with 4 or more and 3 or less rooms. Homes with 3 or fewer had a mean sale  value of $898 958.48 (5477 samples), while homes with 4 or more had a mean sale  value $1 510 530.80 (2373 samples). On either side of the three, YearBuilt is the chosen predictor to separate samples. Both nodes separated homes into samples that were built before or after 1949. For homes with 3 or fewer rooms and built before 1949, the mean sale value is reported to be $1 287 944.43, whereas homes built after 1949 had a mean sale value of $776 425.56. For homes with 4 or more rooms, the mean sale value when built before 1949 is $2 089 394.32 and $1 290 300 when built after 1949. Three of the four nodes on the third layer went on to use the number of bathrooms as the predictor to split the samples. Ultimately, the tree had a depth of 34 layers and 6911 leaves. 

The effect of tree depth on regression performance plot compares the R<sup>2</sup> trends of training and testing data. Both sets improve their scores up until around 7 layers of depth. From that point onwards, the testing set rises to a peak and subsequently quickly declines, whereas the training data continues to improve. Introducing cross-validation showed a similar trend to the testing data in the previous plot, with the mean cross-validation R<sup>2</sup> score improving but then declining after approximately 7 layers of depth. The optimal minimum leaf size was determined to be 20, and it corresponded to a best cross-validation R<sup>2</sup> score of 0.5048. The final optimised tree had a depth of 6 layers, 56 leaves and 111 total nodes. 
|  Metric | Value |
| :--- | :--- |
| Training R<sup>2</sup> | 0.5545 |
| Testing R<sup>2</sup>| 0.4532 | 
| Mean absolute error| $319 416.43 (AUD) | 
| Root mean squared error| $500 309.90 (AUD) | 


## Notebook 2.0
Similar to the first notebook, R<sup>2</sup>, mean absolute error and root mean squared error were selected to measure the performance of the unoptimised tree. 

|  Metric | Value |
| :--- | :--- |
| Training R<sup>2</sup> | 0.999 |
| Testing R<sup>2</sup>| 0.6334 | 
| Mean absolute error| $240 270.17 (AUD) | 
| Root mean squared error| $403 306.17 (AUD) | 

There is immediately a notable difference in the results of the performance metrics between the model that only had 5 predictors and the notebook that has 9 (although hot-one encoding Regionname actually results in there being 16 predictors). The pre-optimised R<sup>2</sup> training score improved by 0.0084, and the test score improved by 0.5531. For the model with more predictors, the mean absolute error was $162 304.46 lower, and the root mean squared error was $245 522.58 lower. These results suggest that the increase in the number of predictors has allowed the model to capture a stronger relationship in the data. The lower error scores may also suggest that more predictors led to more accurate predictions of house values in the dataset. 

The split at the root of the tree used the number of rooms as the decisive predictor. Homes with 3 or fewer rooms had a mean sale value of $900 287.99 (5506 samples), and homes with 4 or more rooms had a mean sale value of $1 505 754.02 (2338 samples). In homes with 3 or fewer rooms, the next predictor selected to split the tree is Yearbuilt, separating homes between those built in 1949 or before and those built in 1950 and beyond . Homes built <=1949 had a mean sale  value of $1 285 918.71 and homes built >=1950 have a mean sale  value of $781 935.14. In homes with 4 or more rooms, Regionname_Southern Metropolitan is the chosen predictor. Homes in the Southern Metropolitan region had a value of $1 143 626.11 and homes outside of that region had a value of $2 257 645.91. In the third layer, both on the right-hand side of the tree (homes with 4 or more rooms, distance from the city centre is chosen as the predictor to split the samples. Whereas on the left-hand side, the number of bathrooms and the number of rooms are selected.

The optimised tree based on maximum tree depth produced the following results:

|  Metric | Value |
| :--- | :--- |
| Training R<sup>2</sup> | 0.7693 |
| Testing R<sup>2</sup>| 0.6757 | 
| Mean absolute error| $240 990.36 (AUD) | 
| Root mean squared error| $379 327.55 (AUD) | 

Once again, like the first notebook, the effect of tree depth on regression performance plot showed the training dataset continuously rising while the test dataset peaks before 10 layers of tree depth. However, unlike the model with only physical predictors about the house, the test dataset performance only slightly drops before plateauing. The performance of the model after conducting a 5-fold cross-validation concludes an optimal tree depth of 7 layers and a best R2 score of 0.6765. The effect of minimum leaf size was evaluated, and it was determined that the optimal minimum leaf size is 10, which corresponded with an R<sup>2</sup> score of 0.6888. The optimal minimum tree depth and leaf size were fitted to the final model and yielded the following results with a tree depth of 7 layers, 98 leaves and 195 nodes:

|  Metric | Value |
| :--- | :--- |
| Training R<sup>2</sup> | 0.7471 |
| Testing R<sup>2</sup>| 0.6763 | 
| Mean absolute error| $242 631.44 (AUD) | 
| Root mean squared error| $378 966.85 (AUD) |

The improvement of the model’s capacity to capture the data yielded a worthy question which centred on trying to identify the importance of each predictor to the model’s performance. The three most important predictors were found to be *Regionname_Southern* *Metropolitan*, *Rooms* and *Distance*. Interestingly, though,  five predictors were found to have no importance. It should be said that zero importance does not directly suggest that the predictor contains no useful information. Those were *Regionname_Eastern Victoria*, *Regionname_Northern Victoria*, *Regionname_Northern Metropolitan*, *Regionname_Western Metropolitan* and *Regionname_Western Victoria*. This appears to suggest that while region played the most prominent role in the model’s predictive reasoning, it was only in relation to whether the house resided in Southern Metropolitan or not. The prominence of regional classification and distance from Melbourne’s central business district suggests that geographical location is an important component of the model’s predictions. However, further analysis would be required to determine how specific regional characteristics influenced the observed price differences.  

# Conclusion
The initial question of this investigation sought to determine to what extent physical attributes can suitably predict housing value. The results demonstrate that physical characteristics provided a useful but incomplete basis for predicting residential property value. The reason for regarding the capability of the physical-only model as incomplete is due to improved results produced after including geographical features. The physical-only model recorded a testing score of 0.4532, and the physical-geographical model increased the score to 0.6763. This indicates that geographical information offers substantial additional predictive value. 

Optimisation also improved the model’s performance. In the second notebook, a training R<sup>2</sup> score of 0.999 suggested high overfitting with the training data. The training R<sup>2</sup> score dropped to 0.7693, reducing the gap between the training and testing R<sup>2</sup> scores. This reduced difference highlights an improvement after optimisation. It should be emphasised that optimisation is not to maximise training accuracy, per se, but rather to identify a tree complexity that generalises. 

A limitation to consider is that approximately 70% of the original observations were excluded because of missing values. This is a significant reduction and has implications for the representativeness of the modelling dataset. Furthermore, the tree identifies associations rather than causal relationships. As such, the results provide evidence of relative predictive contributions and do not function as definitive explanations of how prices are determined. 

# Bibliography
Pino, T. (2016). Melbourne Housing Market. Retrieved from Kaggle: https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market?select=Melbourne_housing_FULL.csv

Kashyap, P. (2024, December 2). Understanding Precision, Recall, and F1 Score Metrics. Retrieved from Medium: https://medium.com/@piyushkashyap045/understanding-precision-recall-and-f1-score-metrics-ea219b908093

