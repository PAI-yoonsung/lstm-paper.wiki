Artificial Neural Networks consist of a densely interconnected group of simple neuron-like threshold switching units. 

> 인공 신경망은 빽빽하게 서로 연결된 뉴런과도 같은 임계점 스위칭 유닛들의 그룹으로 구성됩니다.

Each unit takes a number of real-valued inputs and produces a single real-valued output. 

> 각 유닛은 일정 수의 실수 입력값을 받고 단일 실수 출력값을 만듭니다.

Based on the connectivity between the threshold units and element parameters, these networks can model complex global behaviour.

> 임계 유닛들과 속성 파라미터들 사이의 연결을 기반으로, 네트워크의 복잡한 전역 행동들을 모델링할 수 있습니다.

3.1 The Perceptron  

The most basic type of artificial neuron is called a perceptron. 

> 퍼셉트론은 가장 기본적인 타입의 인공 뉴런입니다.

Perceptrons consist of a number of external input links, a threshold, and a single external
output link. 

> 퍼셉트론은 일정 수의 외부 입력 링크들과 임계점, 단일 외부 출력 링크로 구성됩니다.

Additionally, perceptrons have an internal input, b, called bias. 

> 추가적으로, 퍼셉트론은 b, 바이어스(편향)라고 불리우는 내부 입력도 갖고 있습니다.

The
perceptron takes a vector of real-valued input values, all of which are weighted
by a multiplier. In a previous perceptron training phase, the perceptron learns
these weights on the basis of training data. It sums all weighted input values
and ‘fires’ if the resultant value is above a pre-defined threshold. The output of
the perceptron is always Boolean, and it is considered to have fired if the output
is ‘1’. The deactivated value of the perceptron is ‘−1’, and the threshold value
is, in most cases, ‘0’.
As we only have one unit for the perceptron, we omit the subindexes that
refer to the unit. Given the input vector x = hx1, ..., xni and trained weights
W1, ..., Wn, the perceptron outputs y; which is computed by the formula
y =
(
1 if Pn
i=1 Wixi + b > 0;
−1 otherwise.
3
We refer to z =
Pn
i=1 Wixi as the weighted input, and to s = z + b as the state
of the perceptron. For the perceptron to fire, its state s must exceed the value
of the threshold.
Single perceptron units can already represent a number of useful functions.
Examples are the Boolean functions AND, OR, NAND and NOR. Other functions are only representable using networks of neurons. Single perceptrons are
limited to learning only functions that are linearly separable. In general, a problem is linear and the classes are linearly separable in an n-dimensional space if
the decision surface is an (n − 1)-dimensional hyperplane.
The general structure of a perceptron is shown in Figure 1.
Figure 1: The general structure of the most basic type of artificial neuron,
called a perceptron. Single perceptrons are limited to learning linearly separable
functions.
3.2 Linear Separability
To understand linear separability, it is helpful to visualise the possible inputs
of a perceptron on the axes of a two-dimensional graph. Figure 2 shows representations of the Boolean functions OR and XOR. The OR function is linearly
separable, whereas the XOR function is not. In the figure, pluses are used for
an input where the perceptron fires and minuses, where it does not. If the
pluses and minuses can be completely separated by a single line, the problem
is linearly separable in two dimensions. The weights of the trained perceptron
should represent that line.
4
1
0
0 1
1
0
0 1
+ +
+
+
+
_
_
_
logical XOR
Output
0
1
1
0
0
0 0
1
1 1
1
(linearly separable) (not linearly separable)
Input Input Output
0
1 1
1
0
0
0
0
0
1
1 1
Input Input
1
1 2 1 2
logical OR
Figure 2: Representations of the Boolean functions OR and XOR. The figures
show that the OR function is linearly separable, whereas the XOR function is
not.
5
3.3 The Delta Learning Rule
Perceptron training is learning by imitation, which is called ‘supervised learning’. During the training phase, the perceptron produces an output and compares it with a derived output value provided by the training data. In cases
of misclassification, it then modifies the weights accordingly. [55] show that in
a finite time, the perceptron will converge to reproduce the correct behaviour,
provided that the training examples are linearly separable. Convergence is not
assured if the training data is not linearly separable.
A variety of training algorithms for perceptrons exist, of which the most
common are the perceptron learning rule and the delta learning rule. Both
start with random weights and both guarantee convergence to an acceptable
hypothesis. Using the perceptron learning rule algorithm, the perceptron can
learn from a set of samples A sample is a pair hx, di where x is the input and
d is its label. For the sample hx, di, given the input x = hx1, . . . , xni, the old
weight vector W = hW1, . . . , Wni is updated to the new vector W0 using the
rule
W0
i = Wi + ∆Wi
,
with
∆Wi = η(d − y)xi
,
where y is the output calculated using the input x and the weights W and η
is the learning rate. The learning rate is a constant that controls the degree to
which the weights are changed. As stated before, the initial weight vector W0
has random values. The algorithm will only converge towards an optimum if
the training data is linearly separable, and the learning rate is sufficiently small.
The perceptron rule fails if the training examples are not linearly separable.
The delta learning rule was specifically designed to handle linearly separable
and linearly non-separable training examples. It also calculates the errors between calculated output and output data from training samples, and modifies
the weights accordingly. The modification of weights is achieved by using the
gradient optimisation descent algorithm, which alters them in the direction that
produces the steepest descent along the error surface towards the global minimum error. The delta learning rule is the basis of the error backpropagation
algorithm, which we will discuss later in this section.
3.4 The Sigmoid Threshold Unit
The sigmoid threshold unit is a different kind of artificial neuron, very similar
to the perceptron, but uses a sigmoid function to calculate the output. The
output y is computed by the formula
y =
1
(1 − e−l×s)
,
with
s =
Xn
i=1
Wixi + b,
where b is the bias and l is a positive constant that determines the steepness
of the sigmoid function. The major effect on the perceptron is that the output
6
of the sigmoid threshold unit now has more than two possible values; now, the
output is “squashed” by a continuous function that ranges between 0 and 1.
Accordingly, the function 1
(1−e−l×s)
is called the ‘squashing’ function, because it
maps a very large input domain onto a small range of outputs. For a low total
input value, the output of the sigmoid function is close to zero, whereas it is close
to one for a high total input value. The slope of the sigmoid function is adjusted
by the threshold value. The advantage of neural networks using sigmoid units
is that they are capable of representing non-linear functions. Cascaded linear
units, like the perceptron, are limited to representing linear functions. A sigmoid
threshold unit is sketched in Figure 3.
Figure 3: The sigmoid threshold unit is capable of representing non-linear functions. Its output is a continuous function of its input, which ranges between 0
and 1