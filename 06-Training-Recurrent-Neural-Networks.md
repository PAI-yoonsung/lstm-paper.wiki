The most common methods to train recurrent neural networks are Backpropagation Through Time (BPTT) [62, 74, 75] and Real-Time Recurrent Learning (RTRL) [75, 76], whereas BPTT is the most common method. 

> 순환 신경망을 학습시키기 위한 가장 일반적인 메소드는 Backpropagation Through Time (BPTT) 과 Real-Time Recurrent Learning (RTRL) 알고리즘이다. (BPTT가 제일 흔하게 사용된다)

The main difference between BPTT and RTRL is the way the weight changes are calculated.

> BPTT 와 RTRL 의 주요 차이점은 가중치의 변화가 어떻게 계산되느냐이다.

The original formulation of LSTM-RNNs used a combination of BPTT and RTRL. 

> LSTM-RNNs 의 원본 계산식은 BPTT 와 RTRL 의 조합을 사용한다.

Therefore we cover both learning algorithms in short.

> 그러므로, 이 두 학습 알고리즘에 대해 간략하게 살펴보겠다.

6.1 Backpropagation Through Time

The BPTT algorithm makes use of the fact that, for a finite period of time, there is an FFNN with identical behaviour for every RNN. 

> BPTT 알고리즘은 제한된 시간동안 매번의 RNN에서 동일한 행동을 하는 순전파 신경망이 있다는 점을 이용한다.

To obtain this FFNN, we need to unfold the RNN in time. 

> FFNN 을 얻기 위해선, RNN 을 제시간에 펼쳐야 한다.

Figure 9a shows a simple, fully recurrent neural network with a single two-neuron layer. 

> 그림 9a는 간단하고, 2개의 단일 뉴런 레이어로 된 완전히 연결된 순환 신경망을 보여준다. 

The corresponding feed-forward neural network, shown in Figure 9b, requires a separate layer for each time step with the same weights for all layers. 

> 그림 9b에서 보이는 이에 상응하는 순전파 신경망은, 매 스탭마다 모든 레이어들에 대해 같은 가중치를 갖는 분리된 레이어를 요구한다.

If weights are identical to the RNN, both networks show the same behaviour.

> 만약 가중치가 RNN 과 동일하다면 , 두 신경망은 같은 행동을 보이게 된다.

The unfolded network can be trained using the backpropagation algorithm described in Section 4. 

> 펼쳐진 레이어는 섹션 4에 묘사된 역전파 알고리즘을 사용하여 훈련될 수 있다.

At the end of a training sequence, the network is unfolded in time. 

> 마지막 훈련 단계에서, 신경망은 제시간에 펼쳐지게 된다.

The error is calculated for the output units with existing target values using some chosen error measure. 

> 에러는 몇몇 선택된 에러 측정 방식을 사용하여 존재하는 목표 변수들과 출력 유닛에 대하여 계산된다.

Then, the error is injected backwards into the network and the weight updates for all time steps calculated. 

> 그러고나면, 에러는 네트워크 후방에서 주입되고, 매 반복마다 계산된 에러에 대한 가중치가 갱신된다.

The weights in the recurrent version of the network are updated with the sum of its deltas over all time steps.

> 신경망의 순환 버전의 가중치들은 모든 타임스탭이 종료된 이후의 델타값들의 합에 대하여 갱신된다.

<img src = "https://imgur.com/8yLcfgf.png">

> 그림은 2개의 뉴런 레이어를 가진 간단한 완전 연결 신경망을 보여준다. 각각의 타임 스탭에 대하여 분리된 레이어를 갖는 a와 동일하지만 반복 이후 펼쳐진 네트워크는 b에 그려져있다. 후자는 순전파 신경망을 표현한 것이다.