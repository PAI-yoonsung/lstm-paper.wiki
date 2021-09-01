Recurrent neural networks (RNNs) [74, 75] are dynamic systems; they have an
internal state at each time step of the classification. 

> Recurrent neural networks(RNNs)는 동적 시스템으로, 분류의 각 타임 스탭마다 내부 상태를 갖고있다.

This is due to circular connections between higher- and lower-layer neurons and optional self-feedback connections. 

> 이것은 더 높고, 더 낮은 레이어의 뉴런들 사이의 순환 연결과 선택적 자기응답 연결 때문이다  
*순환 연결*  
*자기응답 연결*  

These feedback connections enable RNNs to propagate data from
earlier events to current processing steps. 

> 이러한 응답 연결들은 RNN 이 이전의 이벤트로부터 현재의 진행 단계로 데이터를 전달할 수 있도록 해준다.

Thus, RNNs build a memory of time series events.

> 즉, RNN은 시계열 이벤트의 메모리를 만든다.

### 5.1 Basic Architecture

RNNs range from partly to fully connected, and two simple RNNs are suggested by [46] and [16]. 

> RNN 의 일부 연결에서 fully connected 까지의 범위를 갖고, 두 가지 간단한 RNN이 [46], [16] 에서 제안된다.

The Elman network is similar to a three-layer neural network,
but additionally, the outputs of the hidden layer are saved in so-called ‘context cells’.

> Elman 네트워크는 3 레이어 신경망과 비슷하지만, 추가적으로 히든 레이어의 출력들은 문맥 셀(context cells) 이라고 불리는 곳에 저장된다.

The output of a context cell is circularly fed back to the hidden neuron along with the originating signal. 

> 문맥 셀의 출력은 순환적으로 히든 뉴런에게 원본 신호와 함께 응답을 준다.

Every hidden neuron has its own context cell and receives input both from the input layer and the context cells. 

> 각 히든 뉴런들은 각자 고유의 문맥셀을 갖고, 입력 레이어와 컨텍스트셀들로부터 입력을 받는다.

Elman networks can be trained with standard error backpropagation, the output from the context cells being simply regarded as an additional input. 

> Elman 네트워크는 일반적인 에러 역전파로 훈련될 수 있고, 문맥셀로부터의 출력은 단순히 추가적인 입력으로써 인식된다.

Figures 5 and 6 show a standard feed-forward network in comparison with such an Elman network.

> 그림 5, 6은 Elman 네트워크와 일반적인 순전파 네트워크의 비교를 보여준다.

1
Figure 6: This figure shows an Elman neural network.
Figure 7: This figure shows a partially recurrent neural network with selffeedback in the hidden layer.
Jordan networks have a similar structure to Elman networks, but the context
cells are instead fed by the output layer. A partial recurrent neural network with
a fully connected recurrent hidden layer is shown in Figure 7. Figure 8 shows a
fully connected RNN.
RNNs need to be trained differently to the feed-forward neural networks
(FFNNs) described in Section 4. This is because, for RNNs, we need to propagate information through the recurrent connections in-between steps. The most
common and well-documented learning algorithms for training RNNs in temporal, supervised learning tasks are backpropagation through time (BPTT) and
real-time recurrent learning (RTRL). In BPTT, the network is unfolded in time
to construct an FFNN. Then, the generalised delta rule is applied to update the
weights. This is an offline learning algorithm in the sense that we first collect
the data and then build the model from the system. In RTRL, the gradient
information is forward propagated. Here, the data is collected online from the
12
Figure 8: This figure shows a fully recurrent neural network (RNN) with selffeedback connections.
system and the model is learned during collection. Therefore, RTRL is an online
learning algorithm.