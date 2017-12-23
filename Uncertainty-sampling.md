# Using uncertainty sampling
When you present unlabelled examples to an active learner, it finds you the most *useful* example and presents it for you to be labelled. This is done by first calculating the *usefulness* of prediction (whatever it means) for each example and select an instance based on the usefulness. The thing is, there are several ways to measure this. They are based upon the classification uncertainty, hence they are called *uncertainty measures*. In modAL, currently you can select from three built-in measures: *classification uncertainty*, *classification margin* and *classification entropy*.

## Page contents
[Classification uncertainty](#uncertainty)
[Classification margin](#margin)
[Classification entropy](#entropy)  

## Classification uncertainty<a name="uncertainty"></a>
The simplest measure is the uncertainty of classification defined by  
![cu-def]  
where ![cu-x] is the instance to be predicted and ![cu-xhat] is the most likely prediction.

[cu-def]: https://chart.apis.google.com/chart?cht=tx&chl=1-P(\hat{x}|x)
[cu-x]: https://chart.apis.google.com/chart?cht=tx&chl=x
[cu-xhat]: https://chart.apis.google.com/chart?cht=tx&chl=\hat{x}

## Classification margin<a name="margin"></a>

## Classification entropy<a name="entropy"></a>

