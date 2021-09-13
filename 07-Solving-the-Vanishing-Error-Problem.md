Standard RNN cannot bridge more than 5–10 time steps ([22]). 

> 통상의 RNN 은 5-10 번의 타임 스탭보다 더 많이 연결될 수 없다.

This is due to that back-propagated error signals tend to either grow or shrink with every time step.

> 이것은 역전파 에러 신호는 매 타임 스탭마다 커지거나 작아지는 경향이 있기 때문이다.

Over many time steps the error therefore typically blows-up or vanishes ([5, 42]). 

> 결과적으로, 많은 타임 스탭을 거듭하게 되면, 일반적으로 에러가 폭발하거나 사라지게 된다([5, 42]).

Blown-up error signals lead straight to oscillating weights, whereas with a vanishing error, learning takes an unacceptable amount of time, or does not work at all.

> 폭발한 에러 신호는 진동하는 가중치로 직결되는 반면, 사라지는 오류는, 학습에 있을 수 없는 시간이 걸리게 되거나, 작동하지 않게 된다.

<img src = "https://imgur.com/pMIsGB6.png">

> 통상의 역전파 알고리즘에 의해 어떻게 기울기가 계산되는지에 대한 설명과 기초 사라지는 에러 분석은 다음과 같다: 우리는 다음 공식을 통해 네트워크가 타임 t' 에서부터 타임 t 까지 훈련한 이후의 가중치를 갱신한다. (첫 번째, 두 번째 그림)  
> 타임 τ (with t` ≤ τ < t) 에서 유닛 u의 역전파된 에러 신호는 20번 공식과 같다.

Consequently, given a fully recurrent neural network with a set of non-input
units U, the error signal that occurs at any chosen output-layer neuron o ∈ O,
at time-step τ , is propagated back through time for t−t' time-steps, with t' < t
to an arbitrary neuron v. 

> 결과적으로, 타임 스탭이 τ 일때, 주어진 완전 순환 신경망과 non-입력 유닛들의 집합 U, 어떠한 출력 레이어 뉴런 o ∈ O 에서 일어나는 에러 신호는, t-t' 타임스탭 내내 뒤로 전파된다. t` < t 일때 중재 뉴런 v 와 함께

This causes the error to be scaled by the following factor:

> 이는 야기한다 에러가 다음의 요소들에 의해 스케일링된다는 것을 뜻한다.

### dictionary  
oscillating: 
