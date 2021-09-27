## 9 Training LSTM-RNNs - the Hybrid Learning Approach

In order to preserve the CEC in LSTM memory block cells, the original formulation of LSTM used a combination of two learning algorithms: BPTT to train network components located after cells, and RTRL to train network components located before and including cells. 

> LSTM 메모리 블록 셀 안의 CEC 를 보존하기 위해, LSTM 의 원본 공식은 두 가지 학습 알고리즘의 조합을 사용했었다:
셀들 뒤에 위치한 네트워크 구성 요소들을 학습시키기 위한 BPTT 와, 셀들 앞에 위치한 네트워크 구성 요소들과 셀들 자체를 학습시키기 위한 RTRL 이다.

The latter units work with RTRL because there are some partial derivatives (related to the state of the cell) that need to be computed during every step, no matter if a target value is given or not at that step. 

> 후방 유닛들은 RTRL 로 작동하게 되는데, 그 이유는 (셀들의 상태와 관련된)편미분이 있기 때문이다. 이들은 현재 스탭에서 목적값이 주어지든 주어지지 않든 매 스탭마다 계산되어야한다.

For now, we only allow the gradient of the cell to be propagated through time, truncating the rest of the gradients for the other recurrent connections.

> 현재는, 오직 셀들의 경사만을 시간에 따라 전파되도록 허락하고, 나머지 다른 순환 연결에 대한 경사들은 잘라낸다.

We define discrete time steps in the form τ = 1, 2, 3, .... Each step has a forward pass and a backward pass; in the forward pass the output/activation of all units are calculated, whereas in the backward pass, the calculation of the error signals for all weights is performed.

> 우리는 이산 타임 스탭들을 τ = 1, 2, 3, .... 의 형태로 정의하고, 각 스탭은 순방향 통과와 역방향 통과를 갖는다; 순방향 통과에서는 모든 유닛들의 출력/활성화 가 계산되고, 반면에 역방향 통과에서는 모든 가중치들에 대한 에러 신호의 계산이 이루어진다.

### 9.1 The Forward Pass
Let M be the set of memory blocks. Let m_c be the c-th memory cell in the memory block m, and W[u,v] be a weight connecting unit u to unit v.

> M 을 메모리 블록들의 집합이라 하자. 이때, m_c 는 메모리 블록 m 안의 c 번째 메모리 셀 이고, W[u,v] 는 유닛 u 와 유닛 v 를 연결하는 가중치가 된다.

In the original formulation of LSTM, each memory block m is associated with one input gate inm and one output gate out_m. 

> LSTM 의 원본 공식에서는, 각 메모리 블록 m 은 연관된다.

The internal state of a memory
cell mc at time τ + 1 is updated according to its state smc
(τ ) and according
to the weighted input zmc
(τ + 1) multiplied by the activation of the input gate
yinm(τ + 1). Then, we use the activation of the output gate zoutm(τ + 1) to
calculate the activation of the cell ymc
(τ + 1).
The activation yinm of the input gate inm is computed as



### dictionary
partial derivatives: 편미분  
truncating: 자르기, 절단  

