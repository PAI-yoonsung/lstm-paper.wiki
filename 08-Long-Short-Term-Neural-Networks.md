8 Long Short-Term Neural Networks

One solution that addresses the vanishing error problem is a gradient-based method called long short-term memory (LSTM) published by [41], [42], [22] and [23]. 

> 배니싱 에러 문제를 해결하기 위한 방법 중 하나는 long short-term memory (LSTM) 라고 불리우는 기울기-기반 메소드이다. 이는 [41], [42], [22], [23] 을 통해 공개되었다.

LSTM can learn how to bridge minimal time lags of more than 1,000 discrete time steps. 

> LSTM 은 1,000 번 이상의 별개의 타임 스탭의 최소 시간 렉을 어떻게 연결하는지 배울 수 있다. (?)

The solution uses constant error carousels (CECs), which enforce a constant error flow within special cells. 

> 이 해결법은 constant error carousels (CECs) 을 사용하고, 이는 정오차가 특수한 셀들 사이를 흐르도록 한다. (?)

Access to the cells is handled by multiplicative gate units, which learn when to grant access.

> 셀들에게 접속하는 것은 접속 허용을 언제할 지를 학습하는 곱셉 게이트 유닛들에 의해 조절된다 

8.1 Constant Error Carousel

Suppose that we have only one unit u with a single connection to itself. 

> 우리가 자기 자신과의 단일 연결을 갖고있는 유닛 u 하나만 갖고 있다고 가정해보자.

The local error back flow of u at a single time-step τ follows from Equation 20 and is given by

> u의 단일 타임스탭 τ에서의 지역 에러 역 흐름은 공식 20번에 의해 유도되고, 이는 다음과 같다.

<img src = "https://imgur.com/CBWCz7f.png">

From Equations 22 and 23 we see that, in order to ensure a constant error flow through u, we need to have

> 우리가 본 공식 22번, 23번으로부터, u를 통한 정오차 흐름을 확신하기위해 우리는 다음을 가져야 한다.

<img src = "https://imgur.com/8lBpTXv.png">

and by integration we have

> 또한 적분을 통해, 우리는 다음을 가지게 된다.

<img src = "https://imgur.com/Gbi6Obk.png">

From this, we learn that f_u must be linear, and that u’s activation must remain
constant over time; i.e.,

> 이를 바탕으로, 우리는 f_u 가 반드시 선형이어야 된다는 점과, u 의 액티베이션이 시간이 지나도 일정하게 남아야만 한다는 것을 배울 수 있다.

<img src = "https://imgur.com/ETr0vNy.png">

This is ensured by using the identity function f_u = id, and by setting W[u,u] = 1.0. 

> 이는 항등 함수 f_u = id 를 사용하는 것과 W[u,u] = 1.0 를 설정하는 것으로 확보될 수 있다.

This preservation of error is called the constant error carousel (CEC), and it is the central feature of LSTM, where short-term memory storage is achieved for extended periods of time.

> 이러한 에러 예방을 constant error carousel (CEC) 라고 부르고, 이는 short-term 한 메모리 저장공간이 연장된 시간을 가질 수 있게해주는 
 LSTM 의 중심적인 특징이다.

Clearly, we still need to handle the connections from other units to the unit u, and this is where the different components of LSTM networks come into the picture.

> 분명히, 우리는 여전히 유닛 u로 향하는 다른 유닛들이 연결을 조절할 필요가 있지만, 이는 LSTM 네트워크의 다른 구성요소에서 처리할 것이다.



### dictionary
discrete: 분리된, 구별된, 개별적인
enforce: 강제하다, 억지로 시키다, 시행하다 
constant error: 정오차(?)