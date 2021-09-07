The most common methods to train recurrent neural networks are Backpropagation Through Time (BPTT) [62, 74, 75] and Real-Time Recurrent Learning (RTRL) [75, 76], whereas BPTT is the most common method. 

> 순환 신경망을 학습시키기 위한 가장 일반적인 메소드는 Backpropagation Through Time (BPTT) 과 Real-Time Recurrent Learning (RTRL) 알고리즘이다. (BPTT가 제일 흔하게 사용된다)

The main difference between BPTT and RTRL is the way the weight changes are calculated.

> BPTT 와 RTRL 의 주요 차이점은 가중치의 변화가 어떻게 계산되느냐이다.

The original formulation of LSTM-RNNs used a combination of BPTT and RTRL. 

> LSTM-RNNs 의 초창기 계산식은 BPTT 와 RTRL 의 조합을 사용한ㅎ다.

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

> Figure 9 는 2개의 뉴런 레이어를 가진 간단한 완전 연결 신경망을 보여준다. 각각의 타임 스탭에 대하여 분리된 레이어를 갖는 a와 동일하지만 반복 이후 펼쳐진 네트워크는 b에 그려져있다. 후자는 순전파 신경망을 표현한 것이다.


<img src = "https://imgur.com/aRZDQpw.png">

> t 는 위의 6번 공식에 의해 주어지게 된다.
> 또한 7번 공식의 가중치가 적용된 입력값도 함께 적용된다.

where v ∈ U ∩Pre (u) and i ∈ I, the set of input units. 

> v ∈ U ∩ Pre (u) 와 i ∈ I 는 입력 유닛들의 집합을 나타낸다.

Note that the inputs to u at time τ +1 are of two types: the environmental input that arrives at time τ +1 via the input units, and the recurrent output from all non-input units in the network produced at time τ . 

> τ +1 타임일 때, u 를 향한 입력값들은 두 가지 타입이 있다: 입력 유닛에 의해 τ +1 타임에 도착하는 환경 입력과 τ 시타임에 네트워크에서 생성된 모든 non-입력 유닛들로부터 오는 순환 출력이다.

If the network is fully connected, then U ∩ Pre (u) is equal to the set U of non-input units. 

> 만약 네트워크가 완전 연결이라면, U ∩ Pre(u) 는 non-입력 유닛의 집합 U와 동일하다.

Let T(τ ) be the set of non-input units for which, at time τ , the output value yu(τ ) of the unit u ∈ T(τ ) should match some target value du(τ ). 

> T(τ) 를 τ 타임의 non-입력 유닛들의 집합이라고 둘 때, u ∈ T(τ ) 유닛의 출력값 yu(τ ) 는 일부 목적 변수 du(τ ) 와 일치해야 한다.

The cost function is the summed error E_total(t', t) for the epoch t', t' + 1, . . . , t, which we want to minimise using a learning algorithm.

> 비용 함수는 에포크 t' 에서 t 까지에 대한 에러의 총합 E_total(t', t) 이다. 우리는 이 에러의 총합을 학습 알고리즘을 사용하여 최소화하는 것을 목표로 한다.

<img src = "https://imgur.com/KA3C5Wc.png">

> 에러의 총합은 8번 공식에 의해 정의된다.
> 타임 τ 에서의 에러 E(τ) 는 목적 함수로 squared error 를 사용하여 정의된다. (9번 공식)
> 타임 τ 에서의 non-입력 유닛 u 의 에러 e_u(τ ) 는 10번 공식을 통해 정의된다.

<img src = "https://imgur.com/ypGyfFq.png">

> 가중치를 적용시키기 위해, τ 타임의 non-입력 유닛 u 의 에러 신호 ϑ_u(τ) 11번 공식과 같이 정의된다.  
> ϑ_u 를 풀게 되면, 12번 식과 동일한 것을 얻게된다.

> t' 시간의 역전파 계산 이후, 가중치는 순환 버전 네트워크의 ∆W[u,v]를 갱신한다. 이는 모든 타임 스탭에 대해 상응하는 가중치 갱신들을 합치는 것으로 마치게 된다.

> BPTT 에 대한 더 자세한  정보는 [74],[62],[76] 에 나와있다.

### 
6.2 Real-Time Recurrent Learning


The RTRL algorithm does not require error propagation. 

> RTRL 알고리즘에서는 에러 전파가 필요하지 않다.

All the information necessary to compute the gradient is collected as the input stream is presented to the network. 

> 기울기를 계산하기 위해 필요한 모든 정보는 네트워크로 제공되는 입력 스트림에 의해 모아지게 된다.

This makes a dedicated training interval obsolete. 

> 이는 특정한 훈련 간격을 필요하지 않게 합니다.

The algorithm comes at significant computational cost per update cycle, and the stored information is non-local; i.e., we need an additional notion called sensitivity of the output, which we’ll explain later. 

> 이 알고리즘은 매 갱신 사이클마다 상당한 계산 자원이 들고, 저장되는 정보가 non-로컬 하다. 즉, 출력의 민감도라 불리우는 추가적인 개념이 필요하고, 이는 나중에 설명할 것이다.

Nevertheless, the memory required depends only on the size of the network and not on the size of the input.

> 반면에, 메모리 요구량은 입력의 크기가 아닌 오직 네트워크의 크기에 의존한다.

Following the notation from the previous section, we will now define for the network units v ∈ I ∪ U and u, k ∈ U, and the time steps t' ≤ τ ≤ t. 

> 다음은 이전 섹션에 나왔던 개념으로, 네트워크 유닛 v ∈ I ∪ U and u, k ∈ U 그리고 타임 스탭 t' ≤ τ ≤ t 를 정의한다.

Unlike BPTT, in RTRL we assume the existence of a label d_k(τ ) at every time τ (given that it is an online algorithm) for every non-input unit k, so the training objective is to minimise the overall network error, which is given at time step τ by

> BPTT 와는 달리, RTRL은 모든 non-입력 유닛 k에 대하여 모든 타임 τ(온라인 알고리즘에서 주어진) 에서 라벨 d_k(τ) 의 존재를 추정한다. 즉, 학습 목적은 다음의 공식을 통해 타임 스탭 τ에서 주어지는 전반적인 네트워크 에러를 최소화하는 것이다. 

<img src = "https://imgur.com/RmWl3dY.png">

> 우리는 총 에러의 기울기를 계산하는 방정식 8이 모든 이전 타임 스탭과 현재 타임 스탭의 기울기들의 합이라는 결론을 지을 수 있다.

<img src = "https://imgur.com/rWxchk3.png">

### dictionary
unroll: 풀다
stream: (사전적 의미)흐름, (데이터 관점)데이터,패킷,비트 등의 일련의 연속성을 갖는 흐름
dedicated: 특정한
interval: 간격
obsolete: 쓸모없는, 필요없는
notion: 개념
assume: 추정하다
equation: 방정식