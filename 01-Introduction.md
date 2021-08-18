### 1 Introduction

This article is an tutorial-like introduction initially developed as supplementary material for lectures focused on Artificial Intelligence. 

> 이 아티클은 인공지능 강의를 목적으로 한 보조 자료로써 제작된 튜토리얼 같은 소개문입니다.

The interested reader can deepen his/her knowledge by understanding Long Short-Term Memory Recurrent Neural Networks (LSTM-RNN) considering its evolution since the early nineties.

> 인공지능에 관심이 있는 독자들이라면, LSTM-RNN 의 90년대 초부터의 진화에 대해 알아보는 것으로 더 깊은 지식을 습득할 수 있을 것입니다.

Todays publications on LSTM-RNN use a slightly different notation and a much more summarized representation of the derivations. 

> 오늘날의 LSTM-RNN 발표물들은 약간 다른 표기법과 더욱 축약된 파생물들의 표시를 사용합니다.

Nevertheless the authors found the presented approach very helpful and we are confident this publication will find its audience.

> 하지만, 글쓴이는 제공되는 접근법이 매우 도움이 되고 이 발표물이 듣는 이들을 찾을 것이라 자신합니다.

Machine learning is concerned with the development of algorithms that automatically improve by practice. Ideally, the more the learning algorithm is run, the better the algorithm becomes. 

> 머신 러닝은 실용적으로 발전된 알고리즘들의 개발과 함께 자연스럽게 고려됐습니다.
> 이상적으로, 학습 알고리즘이 실행될수록 더 나은 알고리즘이 되었습니다.

It is the task of the learning algorithm to create a classifier function from the training data presented. 

> 이것은 주어진 학습 데이터로부터 분류 함수를 만들기 위한 학습 알고리즘 테스크입니다.

The performance of this built classifier is then measured by applying it to previously unseen data.
Artificial Neural Networks (ANN) are inspired by biological learning systems and loosely model their basic functions. Biological learning systems are
1
arXiv:1909.09586v1 [cs.NE] 12 Sep 2019
complex webs of interconnected neurons. Neurons are simple units accepting
a vector of real-valued inputs and producing a single real-valued output. The
most common standard neural network type are feed-forward neural networks.
Here sets of neurons are organised in layers: one input layer, one output layer,
and at least one intermediate hidden layer. Feed-forward neural networks are
limited to static classification tasks. Therefore, they are limited to provide a
static mapping between input and output. To model time prediction tasks we
need a so-called dynamic classifier.
We can extend feed-forward neural networks towards dynamic classification.
To gain this property we need to feed signals from previous timesteps back into
the network. These networks with recurrent connections are called Recurrent
Neural Networks (RNN) [74], [75]. RNNs are limited to look back in time for
approximately ten timesteps [38], [56]. This is due to the fed back signal is
either vanishing or exploding. This issue was addressed with Long Short-Term
Memory Recurrent Neural Networks (LSTM-RNN) [22], [41], [23], [60]. LSTM
networks are to a certain extend biologically plausible [58] and capable to learn
more than 1,000 timesteps, depending on the complexity of the built network
[41].
In the early, ground-breaking papers by Hochreiter [41] and Graves [34], the
authors used different notations which made further development prone to errors
and inconvenient to follow. To address this we developed a unified notation and
did draw descriptive figures to support the interested reader in understanding
the related equations of the early publications.
In the following, we slowly dive into the world of neural networks and specifically LSTM-RNNs with a selection of its most promising extensions documented
so far. We successively explain how neural networks evolved from a single perceptron to something as powerful as LSTM. This includes vanilla LSTM, although not used in practice anymore, as the fundamental evolutionary step.
With this article, we support beginners in the machine learning community to
understand how LSTM works with the intention motivate its further development.
This is the first document that covers LSTM and its extensions in such great
detail.


### dictionary
supplementary material : 보조 자료
notation : 표기법
derivations : 파생물(?)
Ideally : 이상적으로